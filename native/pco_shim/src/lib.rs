use pco::data_types::Number;
use pco::wrapped::FileDecompressor;
use std::slice;

fn decompress_typed<T: Number>(
    header: &[u8],
    chunk_metas: &[&[u8]],
    chunk_page_counts: &[u32],
    pages: &[&[u8]],
    page_n_values: &[u32],
    out_bytes: &mut [u8],
) -> i32 {
    let elem_size = std::mem::size_of::<T>();
    if out_bytes.len() % elem_size != 0 {
        return -2;
    }
    let total_elems = out_bytes.len() / elem_size;
    let mut vals: Vec<T> = vec![T::default(); total_elems];

    let (fd, _) = match FileDecompressor::new(header) {
        Ok(v) => v,
        Err(_) => return -3,
    };

    let mut page_idx: usize = 0;
    let mut out_offset: usize = 0;

    for (chunk_idx, chunk_meta) in chunk_metas.iter().enumerate() {
        let (mut cd, _) = match fd.chunk_decompressor::<T, _>(*chunk_meta) {
            Ok(v) => v,
            Err(_) => return -4,
        };
        let n_pages = chunk_page_counts[chunk_idx] as usize;
        for _ in 0..n_pages {
            if page_idx >= pages.len() {
                return -5;
            }
            let n_vals = page_n_values[page_idx] as usize;
            if out_offset + n_vals > vals.len() {
                return -6;
            }
            let mut pd = match cd.page_decompressor(pages[page_idx], n_vals) {
                Ok(v) => v,
                Err(_) => return -7,
            };
            if pd.read(&mut vals[out_offset..out_offset + n_vals]).is_err() {
                return -8;
            }
            out_offset += n_vals;
            page_idx += 1;
        }
    }

    // Copy decoded little-endian native values into caller's output buffer
    let src = unsafe {
        slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * elem_size)
    };
    out_bytes.copy_from_slice(src);
    0
}

/// Decompresses Vortex `vortex.pco` wrapped chunks/pages into `out_ptr`.
/// `ptype` matches Vortex `PType`:
/// 1=U16, 2=U32, 3=U64, 5=I16, 6=I32, 7=I64, 8=F16, 9=F32, 10=F64.
/// Returns 0 on success, negative error code on failure.
#[no_mangle]
pub unsafe extern "C" fn vortex_pco_decompress(
    ptype: u8,
    header_ptr: *const u8,
    header_len: usize,
    chunk_meta_ptrs: *const *const u8,
    chunk_meta_lens: *const usize,
    n_chunks: usize,
    chunk_page_counts: *const u32,
    page_ptrs: *const *const u8,
    page_lens: *const usize,
    page_n_values: *const u32,
    total_pages: usize,
    out_ptr: *mut u8,
    out_len: usize,
) -> i32 {
    if out_len == 0 {
        return 0;
    }
    if header_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }

    let header = slice::from_raw_parts(header_ptr, header_len);
    let cm_ptrs = if n_chunks > 0 {
        slice::from_raw_parts(chunk_meta_ptrs, n_chunks)
    } else {
        &[]
    };
    let cm_lens = if n_chunks > 0 {
        slice::from_raw_parts(chunk_meta_lens, n_chunks)
    } else {
        &[]
    };
    let cp_counts = if n_chunks > 0 {
        slice::from_raw_parts(chunk_page_counts, n_chunks)
    } else {
        &[]
    };
    let p_ptrs = if total_pages > 0 {
        slice::from_raw_parts(page_ptrs, total_pages)
    } else {
        &[]
    };
    let p_lens = if total_pages > 0 {
        slice::from_raw_parts(page_lens, total_pages)
    } else {
        &[]
    };
    let p_nvals = if total_pages > 0 {
        slice::from_raw_parts(page_n_values, total_pages)
    } else {
        &[]
    };

    let mut chunk_metas: Vec<&[u8]> = Vec::with_capacity(n_chunks);
    for i in 0..n_chunks {
        chunk_metas.push(if cm_lens[i] == 0 {
            &[]
        } else {
            slice::from_raw_parts(cm_ptrs[i], cm_lens[i])
        });
    }

    let mut pages: Vec<&[u8]> = Vec::with_capacity(total_pages);
    for i in 0..total_pages {
        pages.push(if p_lens[i] == 0 {
            &[]
        } else {
            slice::from_raw_parts(p_ptrs[i], p_lens[i])
        });
    }

    let out_bytes = slice::from_raw_parts_mut(out_ptr, out_len);

    match ptype {
        1 => decompress_typed::<u16>(header, &chunk_metas, cp_counts, &pages, p_nvals, out_bytes),
        2 => decompress_typed::<u32>(header, &chunk_metas, cp_counts, &pages, p_nvals, out_bytes),
        3 => decompress_typed::<u64>(header, &chunk_metas, cp_counts, &pages, p_nvals, out_bytes),
        5 => decompress_typed::<i16>(header, &chunk_metas, cp_counts, &pages, p_nvals, out_bytes),
        6 => decompress_typed::<i32>(header, &chunk_metas, cp_counts, &pages, p_nvals, out_bytes),
        7 => decompress_typed::<i64>(header, &chunk_metas, cp_counts, &pages, p_nvals, out_bytes),
        8 => decompress_typed::<half::f16>(header, &chunk_metas, cp_counts, &pages, p_nvals, out_bytes),
        9 => decompress_typed::<f32>(header, &chunk_metas, cp_counts, &pages, p_nvals, out_bytes),
        10 => decompress_typed::<f64>(header, &chunk_metas, cp_counts, &pages, p_nvals, out_bytes),
        _ => -9,
    }
}
