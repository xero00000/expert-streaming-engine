import copy,sys,math
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import qwen4exp_benchmark_replay as replay

def plan():
 return {'config_template':{'exe':'local','args':['old'],'nested':{'items':[1,False,None,'é']},'port':1,'log':'old.log'},'engine_args':['--pack','with spaces','--spec','0'],'runtime':{'port':18091}}
def test_result_is_fully_detached_and_template_is_not_mutated():
 p=plan();before=copy.deepcopy(p);a=replay.strata_engine_config(p,log_path=Path('folder with spaces/log.txt'));b=replay.strata_engine_config(p)
 assert a['args']==p['engine_args'] and a['port']==18091 and a['log']=='folder with spaces/log.txt' and p==before
 a['nested']['items'].append('new');a['args'].append('new');b['nested']['items'][0]=999
 assert p==before and len(a['nested']['items'])==5 and b['args']==p['engine_args']
@pytest.mark.parametrize('port',[1,65535,18091])
def test_valid_ports_and_tuple_args_are_supported(port):
 p=plan();p['runtime']['port']=port;p['engine_args']=tuple(p['engine_args']);out=replay.strata_engine_config(p);assert out['port']==port and type(out['args']) is list and out['log']=='old.log'
@pytest.mark.parametrize('port',[0,-1,65536,True,False,'18091',1.0,None])
def test_invalid_runtime_ports_are_valueerror_and_inputs_unchanged(port):
 p=plan();p['runtime']['port']=port;before=copy.deepcopy(p)
 with pytest.raises(ValueError):replay.strata_engine_config(p)
 assert p==before
@pytest.mark.parametrize('args',['--pack',None,{},[1],[True],['bad\0arg']])
def test_arguments_must_be_strings_without_nul(args):
 p=plan();p['engine_args']=args
 with pytest.raises(ValueError):replay.strata_engine_config(p)
@pytest.mark.parametrize('part,value',[('plan',None),('plan',[]),('config_template',None),('config_template',[]),('runtime',None),('runtime',[]),('runtime',{}),('engine_args',{})])
def test_invalid_or_missing_plan_sections_are_valueerrors(part,value):
 p=plan()
 if part=='plan':p=value
 else:p[part]=value
 with pytest.raises(ValueError):replay.strata_engine_config(p)
@pytest.mark.parametrize('value',[float('nan'),float('inf'),float('-inf'),b'bytes',object(),(1,2),{1:'numeric key'}])
def test_template_must_be_finite_json_tree(value):
 p=plan();p['config_template']['nested']['bad']=value
 with pytest.raises(ValueError):replay.strata_engine_config(p)
def test_cycles_are_valueerrors():
 p=plan();p['config_template']['cycle']=p['config_template']
 with pytest.raises(ValueError):replay.strata_engine_config(p)
def test_shared_acyclic_subtrees_are_allowed_and_detached():
 p=plan();shared={'x':[1]};p['config_template'].update(a=shared,b=shared);out=replay.strata_engine_config(p);out['a']['x'].append(2);assert shared=={'x':[1]}
@pytest.mark.parametrize('log',['new.log',Path('héllo/log file')])
def test_string_or_path_log_override_is_supported(log):
 out=replay.strata_engine_config(plan(),log_path=log);assert out['log']==str(log)
@pytest.mark.parametrize('log',[False,123,b'bad',['bad'],'bad\0log'])
def test_invalid_log_override_is_valueerror(log):
 with pytest.raises(ValueError):replay.strata_engine_config(plan(),log_path=log)
def test_no_filesystem_access_for_config_planning(monkeypatch):
 monkeypatch.setattr(Path,'open',lambda *a,**k:pytest.fail('config planning must not perform I/O'));assert replay.strata_engine_config(plan())['port']==18091

def test_valid_large_integer_metadata_is_preserved_exactly():
 p=plan();p['config_template']['exact_counter']=10**400
 assert replay.strata_engine_config(p)['exact_counter']==10**400

@pytest.mark.parametrize('value',['custom.log',b'bytes.log',123])
def test_custom_pathlike_obeys_declared_string_and_valueerror_contract(value):
 class CustomPath:
  def __fspath__(self):return value
 if isinstance(value,str):
  assert replay.strata_engine_config(plan(),log_path=CustomPath())['log']==value
 else:
  with pytest.raises(ValueError):replay.strata_engine_config(plan(),log_path=CustomPath())
