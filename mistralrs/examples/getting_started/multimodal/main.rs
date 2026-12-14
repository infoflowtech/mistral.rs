/// Simple multimodal model "hello world".
///
/// For a comprehensive example with all supported multimodal model IDs,
/// see `examples/models/multimodal_models/`.
///
/// Run with: `cargo run --release --example multimodal_basic -p mistralrs`
use anyhow::Result;
use mistralrs::{GgufModelBuilder, MultimodalMessages, TextMessageRole};
// use mistralrs::{GgufModelBuilder, IsqBits, ModelBuilder, MultimodalMessages, TextMessageRole};

#[tokio::main]
async fn main() -> Result<()> {
    // let model = ModelBuilder::new("google/gemma-4-E4B-it")
    //     .with_auto_isq(IsqBits::Four)
    //     .with_logging()
    //     .build()
    //     .await?;

    // 1. Build local GGUF model with vision projector (mmproj)
    let model = GgufModelBuilder::new(
        r"C:\Users\Andrew\.lmstudio\models\lmstudio-community\Qwen3.8-27B-GGUF",
        vec!["Qwen3.8-27B-Q4_K_M.gguf"],
    )
    .with_mmproj_files(vec!["mmproj-Qwen3.8-27B-BF16.gguf".to_string()])
    .with_logging()
    .build()
    .await?;

    // let bytes = match reqwest::blocking::get(
    //     "https://cdn.britannica.com/45/5645-050-B9EC0205/head-treasure-flower-disk-flowers-inflorescence-ray.jpg",
    // ) {
    //     Ok(http_resp) => http_resp.bytes()?.to_vec(),
    //     Err(e) => anyhow::bail!(e),
    // };
    // let image = image::load_from_memory(&bytes)?;

    // 2. Load the test image directly from your disk
    let image = image::open(r"C:\Users\Andrew\Documents\ai\temp\test_temp.jpg")?;
    // // Load and force image to standard 1024x1024 dimensions
    // let raw_image = image::open(r"C:\Users\Andrew\Documents\ai\temp\test_temp.jpg")?;
    // let image = raw_image.resize_exact(1024, 1024, image::imageops::FilterType::Triangle);

    // let messages = MultimodalMessages::new().add_image_message(
    //     TextMessageRole::User,
    //     "What is this flower?",
    //     vec![image],
    // );

    // 3. Construct multimodal message
    let messages = MultimodalMessages::new().add_image_message(
        TextMessageRole::User,
        "Please describe this image in detail, explaining the workflow or lifecycle depicted.",
        vec![image],
    );

    let response = model.send_chat_request(messages).await?;

    println!("\n=== Model Response ===\n");
    println!("{}", response.choices[0].message.content.as_ref().unwrap());

    Ok(())
}

/*

 INFO mistralrs_core::pipeline::loaders::auto_device_map: Using automatic device mapping parameters: multimodal[max_seq_len: 4096, max_batch_size: 1, max_image_shape: (1024, 1024), max_num_images: 1].
  INFO mistralrs_core::pipeline::loaders::auto_device_map: The following sub-models will not be device mapped and will be loaded on cuda[0]: vision
  INFO mistralrs_quant::utils::log: Model has 64 repeating layers.
  INFO mistralrs_quant::utils::log: Loading model according to the following repeating layer mappings:
  INFO mistralrs_quant::utils::log: Layers 0-63: cuda[0] (24 GB)
  INFO mistralrs_core::pipeline::multimodal: Loading model weights.
  INFO mistralrs_core::kv_cache::hybrid_cache: Reserved GDN deferred-state storage storage_bytes=56956608
  INFO mistralrs_core: mistral.rs version: 0.9.5
  INFO mistralrs_core: git revision: 9554799f6a42cef974c73cf6137df4df6de9d883
  INFO mistralrs_core: Preloaded 755 Candle CUDA PTX functions.
  INFO mistralrs_core: Pipeline input modalities are [📝 Text, 🖼️ Vision, 🎬 Video]
  INFO mistralrs_core: Pipeline output modalities are [📝 Text]
  INFO mistralrs_core::prefix_cacher: Prefix caching enabled (sequence-level, non-paged attention). Expect higher multi-turn throughput for both text and multimodal.
 ERROR mistralrs_core::engine: prompt step - Model failed with error: shape mismatch in add, lhs: [3822, 1152], rhs: [4992, 1152]
Error: model error: shape mismatch in add, lhs: [3822, 1152], rhs: [4992, 1152]

*/
