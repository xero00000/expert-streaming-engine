import json,os,sys,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import deepseek_v41_dense_repair as repair
@pytest.mark.parametrize('value',[{'key':1},{'unicode':'é','nested':[1,2]},[1,None,False]])
def test_completed_manifest_is_valid_json_with_newline(tmp_path,value):
 p=tmp_path/'manifest file.json';repair.atomic(p,value)
 assert json.loads(p.read_text())==value and p.read_bytes().endswith(b'\n')
 assert list(tmp_path.iterdir())==[p]
def test_unrelated_legacy_staging_file_is_preserved(tmp_path):
 p=tmp_path/'manifest.json';other=p.with_suffix('.json.tmp');other.write_bytes(b'other writer')
 repair.atomic(p,{'new':1});assert other.read_bytes()==b'other writer'
def test_legacy_staging_symlink_cannot_redirect_write(tmp_path):
 p=tmp_path/'manifest.json';victim=tmp_path/'unrelated';victim.write_bytes(b'untouched')
 other=p.with_suffix('.json.tmp');other.symlink_to(victim)
 repair.atomic(p,{'new':1});assert other.is_symlink() and victim.read_bytes()==b'untouched'
def test_serialization_failure_leaves_destination_and_directory_unchanged(tmp_path):
 p=tmp_path/'manifest.json';p.write_bytes(b'old');other=p.with_suffix('.json.tmp');other.write_bytes(b'other')
 before={x.name:x.read_bytes() for x in tmp_path.iterdir()}
 with pytest.raises(TypeError):repair.atomic(p,{'invalid':object()})
 assert {x.name:x.read_bytes() for x in tmp_path.iterdir()}==before
def test_fsync_failure_preserves_destination_and_cleans_own_stage(tmp_path):
 p=tmp_path/'manifest.json';p.write_bytes(b'old')
 with patch.object(repair.os,'fsync',side_effect=OSError('fsync failed')):
  with pytest.raises(OSError):repair.atomic(p,{'new':1})
 assert p.read_bytes()==b'old' and list(tmp_path.iterdir())==[p]
def test_replace_failure_preserves_destination_and_unrelated_stage(tmp_path):
 p=tmp_path/'manifest.json';p.write_bytes(b'old');other=p.with_suffix('.json.tmp');other.write_bytes(b'other')
 with patch.object(repair.os,'replace',side_effect=OSError('publish failed')):
  with pytest.raises(OSError):repair.atomic(p,{'new':1})
 assert p.read_bytes()==b'old' and other.read_bytes()==b'other'
 assert set(tmp_path.iterdir())=={p,other}
def test_publish_uses_unique_same_directory_complete_stage_after_fsync(tmp_path):
 p=tmp_path/'manifest.json';original_replace=os.replace;original_fsync=os.fsync;flushed=[]
 def fsync(fd):flushed.append(True);return original_fsync(fd)
 def publish(source,dest):
  source=Path(source);assert source.parent==p.parent and source!=p.with_suffix('.json.tmp')
  assert json.loads(source.read_text())=={'new':1} and flushed
  return original_replace(source,dest)
 with patch.object(repair.os,'fsync',side_effect=fsync),patch.object(repair.os,'replace',side_effect=publish):repair.atomic(p,{'new':1})
def test_concurrent_writers_publish_complete_independent_files(tmp_path):
 p=tmp_path/'manifest.json';barrier=threading.Barrier(2,timeout=4);original=os.replace
 def publish(source,dest):barrier.wait();return original(source,dest)
 with patch.object(repair.os,'replace',side_effect=publish),ThreadPoolExecutor(max_workers=2) as pool:
  futures=[pool.submit(repair.atomic,p,{'writer':i}) for i in range(2)]
  for future in futures:future.result(timeout=6)
 assert json.loads(p.read_text()) in [{'writer':0},{'writer':1}]
 assert list(tmp_path.iterdir())==[p]


def test_stage_creation_is_exclusive_before_writable_open(tmp_path):
 p=tmp_path/'manifest.json';original_os_open=os.open;original_path_open=Path.open;exclusive=set()
 def os_open(name,flags,*args,**kwargs):
  fd=original_os_open(name,flags,*args,**kwargs)
  if not isinstance(name,int) and Path(name).parent==tmp_path and flags & os.O_CREAT and flags & os.O_EXCL:exclusive.add(str(Path(name)))
  return fd
 def path_open(path,mode='r',*args,**kwargs):
  if path.parent==tmp_path and path!=p and any(c in mode for c in 'wa+') and 'x' not in mode:
   assert str(path) in exclusive,'staging path was not exclusively created'
  stream=original_path_open(path,mode,*args,**kwargs)
  if path.parent==tmp_path and 'x' in mode:exclusive.add(str(path))
  return stream
 with patch.object(repair.os,'open',side_effect=os_open),patch.object(Path,'open',new=path_open):repair.atomic(p,{'new':1})
 assert exclusive and json.loads(p.read_text())=={'new':1}
def test_reused_object_identity_cannot_clobber_an_existing_stage(tmp_path):
 p=tmp_path/'manifest.json';other=p.with_name(p.name+'.tmp.'+str(os.getpid())+'.123');other.write_bytes(b'other writer')
 with patch.object(repair,'id',return_value=123,create=True):repair.atomic(p,{'new':1})
 assert other.read_bytes()==b'other writer' and json.loads(p.read_text())=={'new':1}
