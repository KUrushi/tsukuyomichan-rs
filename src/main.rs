use tsukuyomichan_rs::{confiiguration::get_configuration,
                       telemetry::{get_subscriber, init_subscriber}, Application};
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // テレメトリの初期化
    let subscriber = get_subscriber("tsukuyomichan_tts".to_string(), "info".to_string());
    init_subscriber(subscriber);

    // 2. 設定読み込み
    let configuration = get_configuration().expect("Failed to read configuration.");

    // 3. アプリケーションの構築
    let application = Application::build(configuration).await?;

    tracing::info!("Starting server at port {}", application.port());

    application.run_until_stopped().await?;
    Ok(())
}
