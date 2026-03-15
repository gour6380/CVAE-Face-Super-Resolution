from __future__ import annotations

from pathlib import Path

import nbformat


def test_notebook_contains_module_driven_pipeline():
    nb_path = Path('generative_model.ipynb')
    assert nb_path.exists()

    nb = nbformat.read(nb_path, as_version=4)
    all_code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    all_markdown = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")

    assert "class NotebookConfig" in all_code
    assert "from build_manifest import build_manifests" in all_code
    assert "from check_image_sizes import check_image_sizes" in all_code
    assert "from resize_images import resize_images" in all_code
    assert "from train import TrainConfig, run_training" in all_code
    assert "from evaluate import EvalConfig, run_evaluation" in all_code
    assert "from infer import InferConfig, run_inference" in all_code
    assert "build_manifests(" in all_code
    assert "run_training(train_cfg)" in all_code
    assert "run_evaluation(eval_cfg" in all_code
    assert "run_inference(" in all_code
    assert "infer_num_images" in all_code
    assert "infer_sample_seed" in all_code
    assert "infer_use_test_manifest_only" in all_code
    assert "run_dataset_inspection" in all_code
    assert "inspect_report_dir" in all_code
    assert "save_display_outputs" in all_code
    assert "display_output_dir" in all_code
    assert "display_export_dpi" in all_code
    assert "display_output_records" in all_code
    assert "save_display_figure(" in all_code
    assert "copy_display_image(" in all_code
    assert "write_display_output_manifest()" in all_code
    assert "overlap_train_val" in all_code
    assert "Dataset Download and Verification Bootstrap" in all_markdown
    assert "Dataset Inspection (Task 2 Evidence)" in all_markdown
    assert "THUMBNAILS_GDRIVE_ID" in all_code
    assert "IMAGES_1024_GDRIVE_ID" in all_code
    assert "gdown" in all_code
    assert "zipfile" in all_code
    assert "shutil.rmtree" in all_code
    assert "data' / '_downloads'" in all_code
    assert "images1024x1024" in all_code
    assert "images512x512" in all_code
