import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(ROOT / "tools"))

import gguf  # noqa: E402
from qwen4exp_manifest import inspect_shards  # noqa: E402


def write_shard(path: Path, *, arch: str | None = "qwen4exp", split_no: int | None = None,
                split_count: int | None = None, split_tensors_count: int | None = None,
                tensor_names=("per_layer_token_embd.weight",),
                ple_shape=(8, 4)):
    writer = gguf.GGUFWriter(path, arch if arch is not None else "llama")
    if arch is None:
        del writer.kv_data[0]["general.architecture"]
    if split_no is not None:
        writer.add_uint32("split.no", split_no)
    if split_count is not None:
        writer.add_uint32("split.count", split_count)
    if split_tensors_count is not None:
        writer.add_uint32("split.tensors.count", split_tensors_count)
    for index, name in enumerate(tensor_names):
        if name == "per_layer_token_embd.weight":
            shape = ple_shape
        else:
            shape = (4, 4)
        writer.add_tensor(name, np.zeros(shape, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_unsplit_model_is_accepted(tmp_path):
    path = tmp_path / "model.gguf"
    write_shard(path, tensor_names=("per_layer_token_embd.weight", "blk.0.ffn_up.weight"))
    manifest = inspect_shards([path], include_hashes=False)
    assert manifest["architecture"] == "qwen4exp"
    assert manifest["tensor_count"] == 2
    assert manifest["ple"]["row_count"] == 8
    assert manifest["ple"]["row_size_bytes"] == 4 * 4
    assert [f["name"] for f in manifest["files"]] == ["model.gguf"]


def test_complete_split_set_is_accepted(tmp_path):
    shard0 = tmp_path / "model-00001-of-00002.gguf"
    shard1 = tmp_path / "model-00002-of-00002.gguf"
    write_shard(shard0, split_no=0, split_count=2, split_tensors_count=2,
                tensor_names=("per_layer_token_embd.weight",))
    write_shard(shard1, split_no=1, split_count=2, split_tensors_count=2,
                tensor_names=("blk.0.ffn_down.weight",))
    manifest = inspect_shards(sorted(tmp_path.glob("*.gguf")), include_hashes=False)
    assert manifest["tensor_count"] == 2
    assert len(manifest["files"]) == 2
    assert manifest["files"][0]["split.no"] == 0
    assert manifest["files"][1]["split.no"] == 1


def test_missing_split_index_is_rejected(tmp_path):
    shard0 = tmp_path / "model-00001-of-00002.gguf"
    shard2 = tmp_path / "model-00003-of-00002.gguf"
    write_shard(shard0, split_no=0, split_count=2, split_tensors_count=2,
                tensor_names=("per_layer_token_embd.weight",))
    write_shard(shard2, split_no=2, split_count=2, split_tensors_count=2,
                tensor_names=("blk.0.ffn_down.weight",))
    with pytest.raises(ValueError, match="must be 0"):
        inspect_shards(sorted(tmp_path.glob("*.gguf")), include_hashes=False)


def test_duplicate_split_index_is_rejected(tmp_path):
    shard0 = tmp_path / "model-00001-of-00002.gguf"
    shard1 = tmp_path / "model-00002-of-00002.gguf"
    write_shard(shard0, split_no=0, split_count=2, split_tensors_count=2,
                tensor_names=("per_layer_token_embd.weight",))
    write_shard(shard1, split_no=0, split_count=2, split_tensors_count=2,
                tensor_names=("blk.0.ffn_down.weight",))
    with pytest.raises(ValueError, match="must be 0"):
        inspect_shards(sorted(tmp_path.glob("*.gguf")), include_hashes=False)


def test_out_of_range_split_index_is_rejected(tmp_path):
    shard0 = tmp_path / "model-00001-of-00002.gguf"
    shard9 = tmp_path / "model-00010-of-00002.gguf"
    write_shard(shard0, split_no=0, split_count=2, split_tensors_count=2,
                tensor_names=("per_layer_token_embd.weight",))
    write_shard(shard9, split_no=9, split_count=2, split_tensors_count=2,
                tensor_names=("blk.0.ffn_down.weight",))
    with pytest.raises(ValueError, match="must be 0"):
        inspect_shards(sorted(tmp_path.glob("*.gguf")), include_hashes=False)


def test_split_count_mismatch_is_rejected(tmp_path):
    shard0 = tmp_path / "model-00001-of-00002.gguf"
    shard1 = tmp_path / "model-00002-of-00002.gguf"
    write_shard(shard0, split_no=0, split_count=2, split_tensors_count=2,
                tensor_names=("per_layer_token_embd.weight",))
    write_shard(shard1, split_no=1, split_count=3, split_tensors_count=2,
                tensor_names=("blk.0.ffn_down.weight",))
    with pytest.raises(ValueError, match="inconsistent with"):
        inspect_shards(sorted(tmp_path.glob("*.gguf")), include_hashes=False)


def test_split_count_does_not_match_shard_count(tmp_path):
    shard0 = tmp_path / "model-00001-of-00003.gguf"
    shard1 = tmp_path / "model-00002-of-00003.gguf"
    write_shard(shard0, split_no=0, split_count=3, split_tensors_count=2,
                tensor_names=("per_layer_token_embd.weight",))
    write_shard(shard1, split_no=1, split_count=3, split_tensors_count=2,
                tensor_names=("blk.0.ffn_down.weight",))
    with pytest.raises(ValueError, match="but found 2 shards"):
        inspect_shards(sorted(tmp_path.glob("*.gguf")), include_hashes=False)


def test_total_tensor_count_mismatch_is_rejected(tmp_path):
    shard0 = tmp_path / "model-00001-of-00002.gguf"
    shard1 = tmp_path / "model-00002-of-00002.gguf"
    write_shard(shard0, split_no=0, split_count=2, split_tensors_count=3,
                tensor_names=("per_layer_token_embd.weight",))
    write_shard(shard1, split_no=1, split_count=2, split_tensors_count=3,
                tensor_names=("blk.0.ffn_down.weight",))
    with pytest.raises(ValueError, match="declares 3 tensors, found 2"):
        inspect_shards(sorted(tmp_path.glob("*.gguf")), include_hashes=False)


def test_single_shard_marked_split_count_one_is_accepted(tmp_path):
    shard0 = tmp_path / "model-00001-of-00001.gguf"
    write_shard(shard0, split_no=0, split_count=1, split_tensors_count=2,
                tensor_names=("per_layer_token_embd.weight", "blk.0.ffn_down.weight"))
    manifest = inspect_shards([shard0], include_hashes=False)
    assert manifest["tensor_count"] == 2
    assert manifest["files"][0]["split.count"] == 1


def test_single_shard_claiming_larger_set_is_rejected(tmp_path):
    shard0 = tmp_path / "model-00001-of-00002.gguf"
    write_shard(shard0, split_no=0, split_count=2, split_tensors_count=1,
                tensor_names=("per_layer_token_embd.weight",))
    with pytest.raises(ValueError, match="but found 1 shards"):
        inspect_shards([shard0], include_hashes=False)


def test_single_shard_declared_total_mismatch_is_rejected(tmp_path):
    shard0 = tmp_path / "model-00001-of-00001.gguf"
    write_shard(shard0, split_no=0, split_count=1, split_tensors_count=2,
                tensor_names=("per_layer_token_embd.weight",))
    with pytest.raises(ValueError, match="declares 2 tensors, found 1"):
        inspect_shards([shard0], include_hashes=False)


def test_split_shard_missing_split_fields_is_rejected(tmp_path):
    shard0 = tmp_path / "model-00001-of-00002.gguf"
    shard1 = tmp_path / "model-00002-of-00002.gguf"
    write_shard(shard0, split_no=0, split_count=2, split_tensors_count=2,
                tensor_names=("per_layer_token_embd.weight",))
    write_shard(shard1, tensor_names=("blk.0.ffn_down.weight",))
    with pytest.raises(ValueError, match="requires split.no and split.count"):
        inspect_shards(sorted(tmp_path.glob("*.gguf")), include_hashes=False)


def test_duplicate_tensor_name_across_shards_is_rejected(tmp_path):
    shard0 = tmp_path / "model-00001-of-00002.gguf"
    shard1 = tmp_path / "model-00002-of-00002.gguf"
    write_shard(shard0, split_no=0, split_count=2, split_tensors_count=2,
                tensor_names=("per_layer_token_embd.weight",))
    write_shard(shard1, split_no=1, split_count=2, split_tensors_count=2,
                tensor_names=("per_layer_token_embd.weight",))
    with pytest.raises(ValueError, match="duplicate tensor"):
        inspect_shards(sorted(tmp_path.glob("*.gguf")), include_hashes=False)




@pytest.mark.parametrize("arch", ["llama", None])
def test_wrong_or_missing_architecture_is_rejected(tmp_path, arch):
    path = tmp_path / "model.gguf"
    write_shard(path, arch=arch)
    with pytest.raises(ValueError, match="expected qwen4exp architecture"):
        inspect_shards([path], include_hashes=False)


def test_missing_ple_is_rejected(tmp_path):
    path = tmp_path / "model.gguf"
    write_shard(path, tensor_names=("blk.0.ffn_up.weight",))
    with pytest.raises(ValueError, match="missing per_layer_token_embd.weight"):
        inspect_shards([path], include_hashes=False)


def test_no_paths_is_rejected():
    with pytest.raises(ValueError, match="no GGUF shards found"):
        inspect_shards([], include_hashes=False)








def test_partial_split_metadata_is_rejected(tmp_path):
    path = tmp_path / "partial-metadata.gguf"
    write_shard(path, split_tensors_count=1)
    with pytest.raises(ValueError, match="requires"):
        inspect_shards([path], False)


def test_unmarked_multifile_inventory_is_rejected(tmp_path):
    first = tmp_path / "first.gguf"
    second = tmp_path / "second.gguf"
    write_shard(first)
    write_shard(second, tensor_names=("blk.0.weight",))
    with pytest.raises(ValueError, match="requires"):
        inspect_shards([first, second], False)


def test_real_split_writer_metadata_and_reversed_order(tmp_path):
    writer = gguf.GGUFWriter(tmp_path / "automatic.gguf", "qwen4exp", split_max_tensors=1)
    writer.add_uint32("qwen4exp.block_count", 2)
    writer.add_tensor("per_layer_token_embd.weight", np.zeros((8, 4), dtype=np.float32))
    writer.add_tensor("blk.0.weight", np.zeros((4, 4), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    paths = sorted(tmp_path.glob("*.gguf"))
    assert len(paths) == 2
    assert "general.architecture" not in gguf.GGUFReader(paths[1]).fields
    manifest = inspect_shards(list(reversed(paths)), False)
    assert manifest["tensor_count"] == 2
    assert manifest["metadata"]["general.architecture"] == "qwen4exp"
    assert manifest["metadata"]["qwen4exp.block_count"] == 2
