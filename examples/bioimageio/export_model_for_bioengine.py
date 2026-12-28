"""Export a model for the BioEngine. The export supports only the SAM1 models of micro-sam v1."""

from micro_sam.v1.bioimageio.bioengine_export import export_bioengine_model


def main():
    export_bioengine_model("vit_b", "test-export", opset=12)


if __name__ == "__main__":
    main()
