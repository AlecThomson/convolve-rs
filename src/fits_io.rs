//! FITS image reading and writing.
//!
//! Handles images with 2 to 4 axes. Only the first plane of a 3D or 4D image
//! is used, as in racs_tools.
use std::fs::File;
use std::io::{Cursor, Read, Seek};
use std::path::{Path, PathBuf};

use fitsio_pure::compat::FitsFile;
use fitsio_pure::gzip;
use fitsio_pure::header::Header;
use fitsio_pure::image::{Blank, Region};
use fitsio_pure::stream::FitsReader;
use fitsio_pure::value::Value;
use ndarray::Array2;
use thiserror::Error;

use crate::beam::{Beam, BeamError};
use crate::convolve_uv::PixelScale;
use crate::cube_io::{CubeElem, PixelType};
use crate::header::{create_image, header_from, image_geometry, key, pixel_scale_matrix};
use crate::smooth::BrightnessUnit;

#[derive(Debug, Error)]
pub enum FitsError {
    #[error("FITS I/O error: {0}")]
    Fitsio(#[from] fitsio_pure::compat::errors::Error),
    #[error("missing keyword: {0}")]
    MissingKeyword(String),
    #[error("unsupported NAXIS={0} (expected 2 to 4)")]
    UnsupportedNaxis(i64),
    #[error("invalid header beam: {0}")]
    Beam(#[from] BeamError),
    #[error("shape error: {0}")]
    Shape(#[from] ndarray::ShapeError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<fitsio_pure::Error> for FitsError {
    fn from(e: fitsio_pure::Error) -> Self {
        FitsError::Fitsio(e.into())
    }
}

/// Build an output path from `input`.
///
/// `img.fits` with suffix `smooth` gives `img.smooth.fits`; `prefix` is
/// prepended to the file name and `outdir` replaces the directory.
pub fn output_path(
    input: &Path,
    suffix: Option<&str>,
    prefix: Option<&str>,
    outdir: Option<&Path>,
) -> PathBuf {
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    let mut name = format!("{}{stem}", prefix.unwrap_or_default());
    if let Some(s) = suffix {
        name = format!("{name}.{s}");
    }
    if let Some(ext) = input.extension() {
        name = format!("{name}.{}", ext.to_string_lossy());
    }
    let dir = outdir.unwrap_or_else(|| input.parent().unwrap_or(Path::new(".")));
    dir.join(name)
}

/// Header metadata of a 2D image, or of the first plane of a 3D or 4D one.
#[derive(Debug, Clone)]
pub struct FitsImageHeader {
    pub path: PathBuf,
    pub nx: usize,
    pub ny: usize,
    /// Planes beyond the first (1 for a plain image).
    pub nplanes: usize,
    /// Pixel size along x in degrees.
    pub dx_deg: f64,
    /// Pixel size along y in degrees.
    pub dy_deg: f64,
    /// The full pixel grid, from CD, or PC and CDELT.
    pub pixel_scale: PixelScale,
    pub beam: Beam,
    pub unit: BrightnessUnit,
    pub dtype: PixelType,
}

pub struct FitsImageData<T = f32> {
    pub header: FitsImageHeader,
    pub image: Array2<T>,
}

/// Read the shape, pixel scale, beam and unit of a 2D, 3D or 4D image.
pub fn read_fits_header(path: &Path) -> Result<FitsImageHeader, FitsError> {
    let fptr = FitsFile::open(path)?;
    let (bitpix, dims) = image_geometry(&fptr)?;
    if !(2..=4).contains(&dims.len()) {
        return Err(FitsError::UnsupportedNaxis(dims.len() as i64));
    }
    let nplanes = dims[2..].iter().product();
    if nplanes > 1 {
        tracing::warn!(
            "{}: {nplanes} planes beyond the image axes; only the first is smoothed",
            path.display()
        );
    }
    let (dx_deg, dy_deg, pixel_scale) = read_pixel_scale(&fptr)?;
    let beam = read_header_beam(&fptr)?.ok_or(FitsError::MissingKeyword("BMAJ".into()))?;
    Ok(FitsImageHeader {
        path: path.to_path_buf(),
        nx: dims[0],
        ny: dims[1],
        nplanes,
        dx_deg,
        dy_deg,
        pixel_scale,
        beam,
        unit: read_unit(&fptr, path),
        dtype: PixelType::from_bitpix(bitpix),
    })
}

/// The sizes in degrees of a pixel step along x and y of an open image, and
/// its pixel grid: the full matrix, or just those sizes if it is singular.
pub(crate) fn read_pixel_scale(fptr: &FitsFile) -> Result<(f64, f64, PixelScale), FitsError> {
    let m = pixel_scale_matrix(fptr)?;
    let (dx_deg, dy_deg) = (m[0][0].hypot(m[1][0]), m[0][1].hypot(m[1][1]));
    let scale = PixelScale::matrix(m).unwrap_or(PixelScale::cdelt(dx_deg, dy_deg));
    Ok((dx_deg, dy_deg, scale))
}

/// The bytes of a FITS file, on disk or in memory.
pub(crate) trait Input: Read + Seek {}

impl<T: Read + Seek> Input for T {}

/// Open the FITS file at `path`, decompressing it into memory if it is gzipped.
pub(crate) fn open_input(path: &Path) -> Result<Box<dyn Input>, FitsError> {
    let mut file = File::open(path)?;
    let mut magic = [0; 2];
    file.read_exact(&mut magic)?;
    file.rewind()?;
    if !gzip::is_gzip(&magic) {
        return Ok(Box::new(file));
    }
    let mut packed = Vec::new();
    file.read_to_end(&mut packed)?;
    Ok(Box::new(Cursor::new(gzip::decompress(&packed)?)))
}

/// Read plane `index` of the primary image, scaled by BSCALE and BZERO. BLANK
/// is not applied: those pixels are scaled like any other.
pub(crate) fn read_plane<T: CubeElem>(
    input: &mut dyn Input,
    index: usize,
) -> Result<Vec<T>, FitsError> {
    input.rewind()?;
    let mut reader = FitsReader::seekable(input)?;
    reader.next_hdu()?;
    Ok(reader.read_physical(&Region::Plane(index), Blank::Keep)?)
}

/// Read a 2D image, or the first plane of a 3D or 4D one, in precision `T`.
pub fn read_fits<T: CubeElem>(path: &Path) -> Result<FitsImageData<T>, FitsError> {
    let header = read_fits_header(path)?;
    let image = read_fits_plane(&header)?;
    Ok(FitsImageData { header, image })
}

/// Read the first plane of the image `header` describes.
pub fn read_fits_plane<T: CubeElem>(header: &FitsImageHeader) -> Result<Array2<T>, FitsError> {
    let data = read_plane(&mut *open_input(&header.path)?, 0)?;
    Ok(Array2::from_shape_vec((header.ny, header.nx), data)?)
}

/// Write `image` to `out_path` with the header of `template_path`, the beam
/// set to `new_beam`, and any planes beyond the first dropped.
pub fn write_fits<T: CubeElem>(
    image: &Array2<T>,
    out_path: &Path,
    template_path: &Path,
    new_beam: &Beam,
) -> Result<(), FitsError> {
    let (ny, nx) = image.dim();
    let mut dims = vec![1; image_geometry(&FitsFile::open(template_path)?)?.1.len()];
    dims[0] = nx;
    dims[1] = ny;
    let mut header = header_from(template_path, Some(&dims))?;
    set_header_beam(&mut header, new_beam)?;
    let mut fptr = create_image(&header, template_path, out_path)?;

    let flat = image.as_standard_layout();
    let slice = flat
        .as_slice()
        .ok_or_else(|| FitsError::Io(std::io::Error::other("image is not contiguous")))?;
    let hdu = fptr.primary_hdu()?;
    hdu.write_section(&mut fptr, 0, nx * ny, slice)?;
    drop(fptr);
    gzip_if_named(out_path)
}

/// Gzip the finished image at `path` if its name ends in `.gz`.
pub(crate) fn gzip_if_named(path: &Path) -> Result<(), FitsError> {
    if path.extension().is_some_and(|e| e == "gz") {
        std::fs::write(path, gzip::compress(&std::fs::read(path)?, 1))?;
    }
    Ok(())
}

/// Set BMAJ/BMIN/BPA, replacing the cards copied from the template.
pub(crate) fn set_header_beam(header: &mut Header, beam: &Beam) -> Result<(), FitsError> {
    header.set("BMAJ", Value::Float(beam.major_deg()))?;
    header.set("BMIN", Value::Float(beam.minor_deg()))?;
    header.set("BPA", Value::Float(beam.pa_deg()))?;
    Ok(())
}

/// BMAJ/BMIN/BPA from the primary header, or `None` without BMAJ. BMIN
/// defaults to BMAJ and BPA to 0.
pub(crate) fn read_header_beam(fptr: &FitsFile) -> Result<Option<Beam>, FitsError> {
    let Some(bmaj) = key(fptr, "BMAJ")? else {
        return Ok(None);
    };
    let bmin = key(fptr, "BMIN")?.unwrap_or(bmaj);
    let bpa = key(fptr, "BPA")?.unwrap_or(0.0);
    Ok(Some(Beam::new(bmaj, bmin, bpa)?))
}

/// The brightness unit from BUNIT, warning and assuming Jy/beam if it is
/// missing or not recognised.
pub(crate) fn read_unit(fptr: &FitsFile, path: &Path) -> BrightnessUnit {
    match key::<String>(fptr, "BUNIT") {
        Ok(Some(s)) => BrightnessUnit::from_bunit(&s),
        _ => {
            tracing::warn!(
                "No BUNIT keyword in {}; assuming Jy/beam (flux scaling applied).",
                path.display()
            );
            BrightnessUnit::default()
        }
    }
}
