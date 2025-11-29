use serde::Deserialize;
#[derive(Deserialize)]
pub struct Settings {
    pub application: ApplicationSettings,
}

#[derive(serde::Deserialize)]
pub struct ApplicationSettings {
    pub port: u16,
    pub host: String,
}

pub fn get_configuration() -> Result<Settings, config::ConfigError> {
    let settings = config::Config::builder()
        .set_default("application.port", 8000)?
        .set_default("application.host", "127.0.0.1")?
        .build()?;

    settings.try_deserialize::<Settings>()
}