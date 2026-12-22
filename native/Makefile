.PHONY: all clean

all: libvortex_pco_shim.a

libvortex_pco_shim.a: pco_shim/Cargo.toml pco_shim/src/lib.rs
	cd pco_shim && (cargo build --release --offline 2>/dev/null || cargo build --release)
	cp pco_shim/target/release/libvortex_pco_shim.a libvortex_pco_shim.a

clean:
	rm -f libvortex_pco_shim.a
	rm -rf pco_shim/target
