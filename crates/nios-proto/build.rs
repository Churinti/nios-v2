fn main() -> Result<(), Box<dyn std::error::Error>> {
    let proto = "../../proto/neural_stream.proto";
    println!("cargo:rerun-if-changed={proto}");
    let mut config = prost_build::Config::new();
    config.btree_map(["."]);
    config.compile_protos(&[proto], &["../../proto"])?;
    Ok(())
}
