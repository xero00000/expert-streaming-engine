import json,hashlib,sys,copy
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import qwen4exp_benchmark_replay as replay

def document(payload):
 return {**payload,'workload_sha256':hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
def save(tmp_path,value):
 p=tmp_path/'workload.json';p.write_text(json.dumps(value,ensure_ascii=False));return p
@pytest.mark.parametrize('payload',[{}, {'architecture':'qwen4exp','workload':{'prompt_text':'héllo 世界','prompt_token_ids':[0,2]}}, {'unknown':[None,True,False,0,-4,1.5,{},[]]}, {'large_integer':2**200}])
def test_canonical_hash_and_unknown_json_fields_are_preserved(tmp_path,payload):
 d=document(payload);p=save(tmp_path,d);before=p.read_bytes();assert replay.load_spec(p)==d and p.read_bytes()==before
@pytest.mark.parametrize('value',[None,[],4,True,'text'])
def test_top_level_must_be_object(tmp_path,value):
 with pytest.raises(ValueError):replay.load_spec(save(tmp_path,value))
@pytest.mark.parametrize('digest',[None,False,True,123,[],{},'a'*63,'A'*64,'g'*64,'0'*64])
def test_digest_must_be_exact_lowercase_sha256_and_match(tmp_path,digest):
 d=document({'x':1});d['workload_sha256']=digest
 with pytest.raises(ValueError):replay.load_spec(save(tmp_path,d))
@pytest.mark.parametrize('where',['top','nested','hash'])
def test_duplicate_json_members_are_rejected_at_every_level(tmp_path,where):
 d=document({'x':{'a':1}})
 if where=='top':text=json.dumps(d).replace('"x":','"x":null,"x":',1)
 elif where=='nested':text=json.dumps(d).replace('"a": 1','"a":0,"a":1')
 else:text=json.dumps(d)[:-1]+',"workload_sha256":'+json.dumps(d['workload_sha256'])+'}'
 p=tmp_path/'workload.json';p.write_text(text)
 with pytest.raises(ValueError):replay.load_spec(p)
@pytest.mark.parametrize('value',[float('nan'),float('inf'),float('-inf')])
def test_nonfinite_json_numbers_are_rejected_even_when_hash_matches(tmp_path,value):
 with pytest.raises(ValueError):replay.load_spec(save(tmp_path,document({'nested':[{'value':value}]})))
@pytest.mark.parametrize('literal',['1e400','-1e400'])
def test_finite_syntax_that_overflows_float_is_rejected(tmp_path,literal):
 d=document({'nested':float('inf') if not literal.startswith('-') else float('-inf')});text=json.dumps(d).replace('-Infinity' if literal.startswith('-') else 'Infinity',literal);p=tmp_path/'workload.json';p.write_text(text)
 with pytest.raises(ValueError):replay.load_spec(p)
@pytest.mark.parametrize('raw',[b'{',b'\xff',b'',b'{} trailing'])
def test_malformed_or_non_utf8_data_is_valueerror(tmp_path,raw):
 p=tmp_path/'workload.json';p.write_bytes(raw)
 with pytest.raises(ValueError):replay.load_spec(p)
def test_input_byte_budget_precedes_decode(tmp_path):
 p=tmp_path/'workload.json';p.write_bytes(b' '*(1<<20)+b'{}')
 with pytest.raises(ValueError):replay.load_spec(p)
def test_bounded_read_never_uses_read_text_or_unbounded_read(tmp_path,monkeypatch):
 p=save(tmp_path,document({'x':'y'}));original=Path.open;calls=[]
 class Stream:
  def __init__(self,s):self.s=s
  def __enter__(self):return self
  def __exit__(self,*a):self.s.close()
  def __getattr__(self,k):return getattr(self.s,k)
  def read(self,n=-1):assert 0<n<=(1<<20)+1;calls.append(n);return self.s.read(n)
 monkeypatch.setattr(Path,'open',lambda path,*a,**k:Stream(original(path,*a,**k)))
 monkeypatch.setattr(Path,'read_text',lambda *a,**k:pytest.fail('read_text is unbounded'))
 assert replay.load_spec(p)['x']=='y' and calls
def test_missing_file_error_is_preserved(tmp_path):
 with pytest.raises(FileNotFoundError):replay.load_spec(tmp_path/'missing')
