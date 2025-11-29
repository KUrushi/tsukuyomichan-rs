use tracing::subscriber::set_global_default;
use tracing_subscriber::{layer::SubscriberExt, EnvFilter};
use tracing_subscriber::registry::Registry;
use tracing_bunyan_formatter::{BunyanFormattingLayer, JsonStorageLayer};


/// ログのSubscriberの構築
pub fn get_subscriber(name: String, env_filter: String) -> impl tracing::Subscriber + Send + Sync {
   let env_filter = EnvFilter::try_from_default_env()
       .unwrap_or_else(|_| EnvFilter::new(env_filter));
    let formatting_layer = BunyanFormattingLayer::new(name, std::io::stdout);

    Registry::default()
        .with(env_filter)
        .with(JsonStorageLayer)
        .with(formatting_layer)
}

/// グローバルなSubscriberとして登録する
pub fn init_subscriber(subscriber: impl tracing::Subscriber + Send + Sync) {
    set_global_default(subscriber).expect("Failed to set subscriber");
}