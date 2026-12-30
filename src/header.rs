//! FITS headers: reading keywords, and building the header of an output image.
use std::path::Path;

use fitsio_pure::compat::FitsFile;
use fitsio_pure::compat::errors::Error;
use fitsio_pure::compat::headers::ReadsKey;
use fitsio_pure::compat::sys::KEY_NO_EXIST;
use fitsio_pure::header::{Header, KeywordClass};

use crate::fits_io::FitsError;

/// Read a primary header keyword, or `None` if it is absent.
pub(crate) fn key<T: ReadsKey>(fptr: &FitsFile, name: &str) -> Result<Option<T>, FitsError> {
    match fptr.primary_hdu()?.read_key(fptr, name) {
        Err(Error::Fits(e)) if e.status == KEY_NO_EXIST as i32 => Ok(None),
        r => Ok(Some(r?)),
    }
}

/// A primary header keyword as a flag, or `None` if it is absent. Some writers
/// give a string such as "T" or "TRUE" instead of a logical.
pub(crate) fn key_bool(fptr: &FitsFile, name: &str) -> Result<Option<bool>, FitsError> {
    let Some(text) = key::<String>(fptr, name)? else {
        return Ok(None);
    };
    match text.trim().to_ascii_uppercase().as_str() {
        "T" | "TRUE" => Ok(Some(true)),
        "F" | "FALSE" => Ok(Some(false)),
        _ => Err(other(format!("{name} = {text} is not a logical"))),
    }
}

/// BITPIX and the NAXISn of the primary image.
pub(crate) fn image_geometry(fptr: &FitsFile) -> Result<(i64, Vec<usize>), FitsError> {
    let hdu = fptr.primary_hdu()?;
    let naxis: i64 = hdu.read_key(fptr, "NAXIS")?;
    let dims = (1..=naxis)
        .map(|i| Ok(hdu.read_key::<i64>(fptr, &format!("NAXIS{i}"))? as usize))
        .collect::<Result<_, FitsError>>()?;
    Ok((hdu.read_key(fptr, "BITPIX")?, dims))
}

/// The linear pixel-to-world matrix of the first two axes in degrees, signs
/// kept: `m[i][j]` is the step along world axis `i + 1` per pixel step along
/// axis `j + 1`, as astropy's `pixel_scale_matrix`.
///
/// Uses the CD matrix when present, else CDELTi with PCi_j. CUNIT1/2 may be
/// deg (the default), arcmin, arcsec or rad.
pub(crate) fn pixel_scale_matrix(fptr: &FitsFile) -> Result<[[f64; 2]; 2], FitsError> {
    let mut has_cd = false;
    for name in ["CD1_1", "CD1_2", "CD2_1", "CD2_2"] {
        has_cd |= key::<f64>(fptr, name)?.is_some();
    }
    let mut m = [[0.0; 2]; 2];
    for i in 1..=2 {
        let row_scale = if has_cd {
            1.0
        } else {
            key(fptr, &format!("CDELT{i}"))?
                .ok_or_else(|| FitsError::MissingKeyword(format!("CDELT{i} or CD{i}_{i}")))?
        };
        let unit: Option<String> = key(fptr, &format!("CUNIT{i}"))?;
        let deg = match unit.as_deref().unwrap_or("").trim().to_lowercase().as_str() {
            "" | "deg" => 1.0,
            "arcmin" => 1.0 / 60.0,
            "arcsec" => 1.0 / 3600.0,
            "rad" => 180.0 / std::f64::consts::PI,
            _ => return Err(other(format!("unknown angle unit CUNIT{i}={unit:?}"))),
        };
        for j in 1..=2 {
            let v = if has_cd {
                key(fptr, &format!("CD{i}_{j}"))?.unwrap_or(0.0)
            } else {
                let diag = if i == j { 1.0 } else { 0.0 };
                key(fptr, &format!("PC{i}_{j}"))?.unwrap_or(diag)
            };
            m[i - 1][j - 1] = v * row_scale * deg;
        }
    }
    Ok(m)
}

fn other(msg: String) -> FitsError {
    FitsError::Io(std::io::Error::other(msg))
}

/// The header of `template` for an image of shape `dims` (`dims[0]` = NAXIS1;
/// default: the template's). Integer templates give a float image, since
/// smoothed values are fractional and blanked pixels are NaN.
pub(crate) fn header_from(template: &Path, dims: Option<&[usize]>) -> Result<Header, FitsError> {
    let fptr = FitsFile::open(template)?;
    let (bitpix, template_dims) = image_geometry(&fptr)?;
    let bitpix = if bitpix > 0 { -32 } else { bitpix };
    let mut header = Header::primary(bitpix, dims.unwrap_or(&template_dims))?;
    let mut cards = fptr.primary_hdu()?.read_header(&fptr)?;
    cards.retain(|name| {
        use KeywordClass::{Checksum, Scaling, Structure};
        !matches!(KeywordClass::of(name), Structure | Scaling | Checksum)
    });
    header.append(&cards);
    Ok(header)
}

/// Create the image `header` describes at `path`, replacing any file there but
/// `template`, and open it for writing. Its pixels are zero, and take no disk
/// space until written.
pub(crate) fn create_image(
    header: &Header,
    template: &Path,
    path: &Path,
) -> Result<FitsFile, FitsError> {
    if matches!((template.canonicalize(), path.canonicalize()), (Ok(a), Ok(b)) if a == b) {
        return Err(other(format!(
            "output {} is the input image",
            path.display()
        )));
    }
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    Ok(FitsFile::create(path)
        .with_header(header)
        .in_place()
        .open()?)
}
