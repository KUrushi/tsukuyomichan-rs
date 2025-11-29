pub mod telemetry;
pub mod confiiguration;
mod engine;

use axum::{routing::get, Router};
use std::net::TcpListener;
use tower_http::trace::TraceLayer;

async fn health_check() -> &'static str {
    "Tsukuyomichan TTS is ready"
}

pub struct Application {
    port: u16,
    server: std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), std::io::Error>> + Send>>
}

impl Application {
    pub async fn build(settings: confiiguration::Settings) -> Result<Self, anyhow::Error> {
        let address = format!("{}:{}", settings.application.host, settings.application.port);
        let listener = TcpListener::bind(address)?;
        let port = listener.local_addr().unwrap().port();
        let server = run(listener)?;

        Ok(Self {
            port,
            server: Box::pin(server)
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub async fn run_until_stopped(self) -> Result<(), std::io::Error> {
        self.server.await
    }
}

pub fn run(listener: TcpListener) -> Result<impl std::future::Future<Output=Result<(), std::io::Error>>, std::io::Error> {
    let app = Router::new()
        .route("/health_check", get(health_check))
        .layer(TraceLayer::new_for_http());
    let server = axum::serve(tokio::net::TcpListener::from_std(listener)?, app);
    Ok(server.into_future())
}