pub(super) const HALF_TO_F32: &str = r#"
fn half_to_f32(bits: u32) -> f32 {
    let sign = (bits & 0x8000u) << 16u;
    let exp = (bits >> 10u) & 0x1fu;
    let mant = bits & 0x3ffu;
    if (exp == 0u) {
        if (mant == 0u) {
            return bitcast<f32>(sign);
        }
        var e = -14;
        var m = mant;
        while ((m & 0x400u) == 0u) {
            m <<= 1u;
            e -= 1;
        }
        return bitcast<f32>(sign | (u32(e + 127) << 23u) | ((m & 0x3ffu) << 13u));
    }
    if (exp == 31u) {
        return bitcast<f32>(sign | 0x7f800000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

"#;

pub(super) const F32_TO_F16: &str = r#"
fn f32_to_f16_bits(value: f32) -> u32 {
    let bits = bitcast<u32>(value);
    let sign = (bits >> 16u) & 0x8000u;
    let exponent = i32((bits >> 23u) & 0xffu);
    let mantissa = bits & 0x7fffffu;
    if (exponent == 255) {
        return sign | 0x7c00u | (mantissa >> 13u);
    }
    var new_exp = exponent - 127 + 15;
    if (new_exp >= 31) {
        return sign | 0x7c00u;
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return sign;
        }
        let shift = u32(14 - new_exp);
        let rounded = ((mantissa | 0x800000u) + (1u << (shift - 1u))) >> shift;
        return sign | rounded;
    }
    var rounded_mantissa = mantissa;
    let bias = 0x0fffu + ((rounded_mantissa >> 13u) & 1u);
    rounded_mantissa += bias;
    if ((rounded_mantissa & 0x800000u) != 0u) {
        rounded_mantissa = 0u;
        new_exp += 1;
    }
    return sign | (u32(new_exp) << 10u) | (rounded_mantissa >> 13u);
}

"#;
