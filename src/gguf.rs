use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Debug, Clone)]
pub enum GgufVal {
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
    I64(i64),
    Bool(bool),
    Str(String),
    BoolArr(Vec<bool>),
    U32Arr(Vec<u32>),
    I32Arr(Vec<i32>),
    U64Arr(Vec<u64>),
    I64Arr(Vec<i64>),
    F32Arr(Vec<f32>),
    StrArr(Vec<String>),
    Other,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub qtype: u32,
    pub offset: u64,
    pub nbytes: usize,
}

pub struct GgufFile {
    pub path: String,
    pub kv: HashMap<String, GgufVal>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
    pub data_start: u64,
}

pub fn ggml_type_block_info(qtype: u32) -> Result<(usize, usize)> {
    match qtype {
        0 => Ok((1, 4)),      // F32
        1 => Ok((1, 2)),      // F16
        2 => Ok((32, 18)),    // Q4_0
        6 => Ok((32, 22)),    // Q5_0
        8 => Ok((32, 34)),    // Q8_0
        10 => Ok((256, 84)),  // Q2_K
        11 => Ok((256, 110)), // Q3_K
        12 => Ok((256, 144)), // Q4_K
        13 => Ok((256, 176)), // Q5_K
        14 => Ok((256, 210)), // Q6_K
        30 => Ok((1, 2)),     // BF16
        _ => bail!("Unsupported GGML quant type {}", qtype),
    }
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}
fn read_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_val<R: Read + Seek>(r: &mut R, vtype: u32, keep_large_array: bool) -> Result<GgufVal> {
    match vtype {
        0 | 1 => { let _ = read_u8(r)?; Ok(GgufVal::Other) }
        2 | 3 => { let _ = read_u16(r)?; Ok(GgufVal::Other) }
        4 => Ok(GgufVal::U32(read_u32(r)?)),
        5 => Ok(GgufVal::I32(read_i32(r)?)),
        6 => Ok(GgufVal::F32(read_f32(r)?)),
        7 => Ok(GgufVal::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufVal::Str(read_string(r)?)),
        10 => Ok(GgufVal::U64(read_u64(r)?)),
        11 => Ok(GgufVal::I64(read_i64(r)?)),
        12 => { let _ = read_u64(r)?; Ok(GgufVal::Other) }
        9 => {
            let atype = read_u32(r)?;
            let alen = read_u64(r)? as usize;
            if !keep_large_array && alen > 1024 {
                if atype == 8 {
                    for _ in 0..alen {
                        let slen = read_u64(r)? as i64;
                        r.seek(SeekFrom::Current(slen))?;
                    }
                } else {
                    let esz: i64 = match atype {
                        0 | 1 | 7 => 1,
                        2 | 3 => 2,
                        4 | 5 | 6 => 4,
                        10 | 11 | 12 => 8,
                        _ => bail!("unknown array elem type {}", atype),
                    };
                    r.seek(SeekFrom::Current(esz * alen as i64))?;
                }
                return Ok(GgufVal::Other);
            }
            match atype {
                7 => {
                    let mut v = Vec::with_capacity(alen);
                    for _ in 0..alen { v.push(read_u8(r)? != 0); }
                    Ok(GgufVal::BoolArr(v))
                }
                4 => {
                    let mut v = Vec::with_capacity(alen);
                    for _ in 0..alen { v.push(read_u32(r)?); }
                    Ok(GgufVal::U32Arr(v))
                }
                5 => {
                    let mut v = Vec::with_capacity(alen);
                    for _ in 0..alen { v.push(read_i32(r)?); }
                    Ok(GgufVal::I32Arr(v))
                }
                6 => {
                    let mut v = Vec::with_capacity(alen);
                    for _ in 0..alen { v.push(read_f32(r)?); }
                    Ok(GgufVal::F32Arr(v))
                }
                8 => {
                    let mut v = Vec::with_capacity(alen);
                    for _ in 0..alen { v.push(read_string(r)?); }
                    Ok(GgufVal::StrArr(v))
                }
                10 => {
                    let mut v = Vec::with_capacity(alen);
                    for _ in 0..alen { v.push(read_u64(r)?); }
                    Ok(GgufVal::U64Arr(v))
                }
                11 => {
                    let mut v = Vec::with_capacity(alen);
                    for _ in 0..alen { v.push(read_i64(r)?); }
                    Ok(GgufVal::I64Arr(v))
                }
                _ => {
                    for _ in 0..alen { let _ = read_val(r, atype, false)?; }
                    Ok(GgufVal::Other)
                }
            }
        }
        _ => bail!("Unknown GGUF value type {}", vtype),
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_str = path.as_ref().to_string_lossy().into_owned();
        let file = File::open(&path).with_context(|| format!("Cannot open GGUF: {}", path_str))?;
        let mut r = BufReader::with_capacity(4 * 1024 * 1024, file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            bail!("Invalid GGUF magic");
        }
        let version = read_u32(&mut r)?;
        if version < 2 || version > 3 {
            bail!("Unsupported GGUF version {}", version);
        }
        let n_tensors = read_u64(&mut r)? as usize;
        let n_kv = read_u64(&mut r)? as usize;

        let mut kv = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = read_string(&mut r)?;
            let vtype = read_u32(&mut r)?;
            let keep_large = key == "tokenizer.ggml.tokens"
                || key == "tokenizer.ggml.merges"
                || key == "tokenizer.ggml.token_type";
            let val = read_val(&mut r, vtype, keep_large)?;
            kv.insert(key, val);
        }

        let align: u64 = match kv.get("general.alignment") {
            Some(GgufVal::U32(a)) => *a as u64,
            _ => 32,
        };

        let mut tensors = HashMap::with_capacity(n_tensors);
        let mut tensor_order = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_string(&mut r)?;
            let ndims = read_u32(&mut r)? as usize;
            let mut dims = Vec::with_capacity(ndims);
            let mut nelem: u64 = 1;
            for _ in 0..ndims {
                let d = read_u64(&mut r)?;
                dims.push(d);
                nelem *= d;
            }
            let qtype = read_u32(&mut r)?;
            let offset = read_u64(&mut r)?;
            let (bsz, bbytes) = ggml_type_block_info(qtype)?;
            let nbytes = ((nelem as usize) / bsz) * bbytes;
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo { name, dims, qtype, offset, nbytes },
            );
        }

        let pos = r.stream_position()?;
        let data_start = ((pos + align - 1) / align) * align;

        Ok(Self {
            path: path_str,
            kv,
            tensors,
            tensor_order,
            data_start,
        })
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        match self.kv.get(key) {
            Some(GgufVal::U32(v)) => Some(*v),
            Some(GgufVal::I32(v)) => Some(*v as u32),
            Some(GgufVal::U64(v)) => Some(*v as u32),
            Some(GgufVal::I64(v)) => Some(*v as u32),
            _ => None,
        }
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        match self.kv.get(key) {
            Some(GgufVal::F32(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.kv.get(key) {
            Some(GgufVal::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn get_bool_vec(&self, key: &str) -> Option<Vec<bool>> {
        match self.kv.get(key) {
            Some(GgufVal::BoolArr(v)) => Some(v.clone()),
            Some(GgufVal::U32Arr(v)) => Some(v.iter().map(|&x| x != 0).collect()),
            _ => None,
        }
    }

    pub fn get_u32_vec(&self, key: &str) -> Option<Vec<u32>> {
        match self.kv.get(key) {
            Some(GgufVal::U32Arr(v)) => Some(v.clone()),
            Some(GgufVal::I32Arr(v)) => Some(v.iter().map(|&x| x as u32).collect()),
            Some(GgufVal::U64Arr(v)) => Some(v.iter().map(|&x| x as u32).collect()),
            Some(GgufVal::I64Arr(v)) => Some(v.iter().map(|&x| x as u32).collect()),
            Some(GgufVal::BoolArr(v)) => Some(v.iter().map(|&b| if b { 1 } else { 0 }).collect()),
            _ => None,
        }
    }

    pub fn get_u64_vec(&self, key: &str) -> Option<Vec<u64>> {
        match self.kv.get(key) {
            Some(GgufVal::U64Arr(v)) => Some(v.clone()),
            Some(GgufVal::I64Arr(v)) => Some(v.iter().map(|&x| x as u64).collect()),
            Some(GgufVal::U32Arr(v)) => Some(v.iter().map(|&x| x as u64).collect()),
            Some(GgufVal::I32Arr(v)) => Some(v.iter().map(|&x| x as u64).collect()),
            _ => None,
        }
    }

    pub fn read_tensor_bytes(&self, file: &mut File, name: &str) -> Result<Vec<u8>> {
        let info = self.tensors.get(name).with_context(|| format!("Missing tensor: {}", name))?;
        let mut buf = vec![0u8; info.nbytes];
        file.seek(SeekFrom::Start(self.data_start + info.offset))?;
        file.read_exact(&mut buf)?;
        Ok(buf)
    }

    pub fn read_tensor_into(&self, file: &mut File, name: &str, dst: &mut [u8]) -> Result<()> {
        let info = self.tensors.get(name).with_context(|| format!("Missing tensor: {}", name))?;
        if dst.len() < info.nbytes {
            bail!("Buffer too small for {}: {} < {}", name, dst.len(), info.nbytes);
        }
        file.seek(SeekFrom::Start(self.data_start + info.offset))?;
        file.read_exact(&mut dst[..info.nbytes])?;
        Ok(())
    }
}
