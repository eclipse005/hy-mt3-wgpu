use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;

use super::QuantType;

#[derive(Debug, Clone)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    String(String),
    Bool(bool),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            Self::I64(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::U64(v) => i64::try_from(*v).ok(),
            Self::I64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub quant: QuantType,
    pub offset: u64,
    pub byte_len: usize,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Clone)]
pub struct GgufReader {
    pub(crate) mmap: Arc<Mmap>,
    pub version: u32,
    pub metadata: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: usize,
}

impl GgufReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap =
            unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
        Self::from_mmap(Arc::new(mmap))
    }

    fn from_mmap(mmap: Arc<Mmap>) -> Result<Self> {
        let mut cursor = Cursor::new(mmap.as_ref());
        if cursor.take(4)? != b"GGUF" {
            bail!("not a GGUF file");
        }
        let version = cursor.u32()?;
        if !(2..=3).contains(&version) {
            bail!("unsupported GGUF version {version}");
        }
        let tensor_count = cursor.u64()?;
        let metadata_count = cursor.u64()?;
        if tensor_count > 1_000_000 || metadata_count > 1_000_000 {
            bail!("unreasonable GGUF counts: {tensor_count} tensors, {metadata_count} metadata entries");
        }

        let mut metadata = HashMap::with_capacity(metadata_count as usize);
        for _ in 0..metadata_count {
            let key = cursor.string()?;
            let value = cursor.value()?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = cursor.string()?;
            let n_dims = cursor.u32()? as usize;
            if n_dims == 0 || n_dims > 4 {
                bail!("tensor {name}: unsupported rank {n_dims}");
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cursor.u64()?);
            }
            let quant = QuantType::from_id(cursor.u32()?)
                .ok_or_else(|| anyhow!("tensor {name}: unknown GGML type"))?;
            let offset = cursor.u64()?;
            let cols = usize::try_from(dims[0]).context("tensor dimension exceeds usize")?;
            let rows = dims[1..]
                .iter()
                .try_fold(1usize, |acc, v| acc.checked_mul(usize::try_from(*v).ok()?))
                .context("tensor dimensions overflow")?;
            if cols == 0 || rows == 0 || cols % quant.block_len() != 0 {
                bail!("tensor {name}: invalid shape {:?} for {quant}", dims);
            }
            let blocks = cols
                .checked_div(quant.block_len())
                .context("invalid block count")?;
            let row_bytes = blocks
                .checked_mul(quant.block_bytes())
                .context("tensor row size overflow")?;
            let byte_len = row_bytes
                .checked_mul(rows)
                .context("tensor byte size overflow")?;
            tensors.push(TensorInfo {
                name,
                dims,
                quant,
                offset,
                byte_len,
                rows,
                cols,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(Value::as_u64)
            .unwrap_or(32);
        if alignment == 0 || alignment > 4096 || !alignment.is_power_of_two() {
            bail!("invalid GGUF alignment {alignment}");
        }
        let data_offset = cursor
            .pos
            .checked_add(alignment as usize - 1)
            .ok_or_else(|| anyhow!("alignment overflow"))?;
        let data_offset = data_offset & !(alignment as usize - 1);
        if data_offset > mmap.len() {
            bail!(
                "GGUF data offset {data_offset} exceeds file size {}",
                mmap.len()
            );
        }
        for tensor in &tensors {
            let start = data_offset
                .checked_add(tensor.offset as usize)
                .context("tensor offset overflow")?;
            let end = start
                .checked_add(tensor.byte_len)
                .context("tensor end overflow")?;
            if end > mmap.len() {
                bail!("tensor {} extends beyond the file", tensor.name);
            }
        }

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    pub fn tensor_data(&self, name: &str) -> Result<&[u8]> {
        let tensor = self
            .tensor(name)
            .ok_or_else(|| anyhow!("missing tensor {name}"))?;
        let start = self.data_offset + tensor.offset as usize;
        Ok(&self.mmap[start..start + tensor.byte_len])
    }

    pub fn row_data(&self, name: &str, row: usize) -> Result<&[u8]> {
        let tensor = self
            .tensor(name)
            .ok_or_else(|| anyhow!("missing tensor {name}"))?;
        self.row_data_for(tensor, row)
    }

    pub fn row_data_for(&self, tensor: &TensorInfo, row: usize) -> Result<&[u8]> {
        if row >= tensor.rows {
            bail!("row {row} out of bounds for {}", tensor.name);
        }
        let row_bytes = tensor.byte_len / tensor.rows;
        let start = self.data_offset + tensor.offset as usize + row * row_bytes;
        Ok(&self.mmap[start..start + row_bytes])
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(len).context("GGUF read overflow")?;
        let bytes = self
            .data
            .get(self.pos..end)
            .context("truncated GGUF file")?;
        self.pos = end;
        Ok(bytes)
    }

    fn u8(&mut self) -> Result<u64> {
        Ok(self.take(1)?[0] as u64)
    }

    fn i8(&mut self) -> Result<i64> {
        Ok(self.take(1)?[0] as i8 as i64)
    }

    fn u16(&mut self) -> Result<u64> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64)
    }

    fn i16(&mut self) -> Result<i64> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn i32(&mut self) -> Result<i64> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()) as i64)
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f64> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()) as f64)
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        if len > self.data.len().saturating_sub(self.pos) as u64 {
            bail!("GGUF string length {len} exceeds remaining data");
        }
        let bytes = self.take(len as usize)?;
        Ok(String::from_utf8(bytes.to_vec()).context("GGUF string is not UTF-8")?)
    }

    fn value(&mut self) -> Result<Value> {
        let tag = self.u32()?;
        Ok(match tag {
            0 => Value::U64(self.u8()?),
            1 => Value::I64(self.i8()?),
            2 => Value::U64(self.u16()?),
            3 => Value::I64(self.i16()?),
            4 => Value::U64(self.u32()? as u64),
            5 => Value::I64(self.i32()?),
            6 => Value::F64(self.f32()?),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::String(self.string()?),
            9 => {
                let element_tag = self.u32()?;
                let len = self.u64()?;
                if len > self.data.len().saturating_sub(self.pos) as u64 {
                    bail!("GGUF array length {len} exceeds remaining data");
                }
                let mut values = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    values.push(self.value_as(element_tag)?);
                }
                Value::Array(values)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => Value::F64(self.f64()?),
            _ => bail!("unknown GGUF value type {tag}"),
        })
    }

    fn value_as(&mut self, tag: u32) -> Result<Value> {
        Ok(match tag {
            0 => Value::U64(self.u8()?),
            1 => Value::I64(self.i8()?),
            2 => Value::U64(self.u16()?),
            3 => Value::I64(self.i16()?),
            4 => Value::U64(self.u32()? as u64),
            5 => Value::I64(self.i32()?),
            6 => Value::F64(self.f32()?),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::String(self.string()?),
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => Value::F64(self.f64()?),
            _ => bail!("nested GGML arrays are not supported"),
        })
    }
}
