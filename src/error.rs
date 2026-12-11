use std::fmt;

#[derive(Debug)]
pub enum Error {
    InvalidArgument(String),
    NotTrained,
    Io(std::io::Error),
    Format(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
            Error::NotTrained => write!(f, "index is not trained; call train() first"),
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Format(m) => write!(f, "bad index file: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

macro_rules! bail_arg {
    ($($t:tt)*) => { return Err($crate::error::Error::InvalidArgument(format!($($t)*))) };
}
pub(crate) use bail_arg;
