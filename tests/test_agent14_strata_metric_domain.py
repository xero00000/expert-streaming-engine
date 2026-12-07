import json,sys,copy
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import qwen4exp_benchmark_replay as replay
@pytest.mark.parametrize('payload',[None,'',' ','bad','[]','null','true','42','"text"'])
def test_non_object_and_invalid_json_are_empty(payload):assert replay.parse_strata_metrics(payload)=={}
@pytest.mark.parametrize('error',[{},[],False,0,'','failed'])
def test_non_null_error_discards_all_success_metrics(error):assert replay.parse_strata_metrics(json.dumps({'error':error,'usage':{'total_tokens':1},'timings':{'predicted_ms':0}}))=={}
def test_valid_zero_partial_and_unknown_fields_are_preserved():
 value={'error':None,'usage':{'prompt_tokens':0,'completion_tokens':2,'total_tokens':2,'provider':{'note':'keep'}},'timings':{'cache_n':0,'predicted_n':2,'predicted_ms':0.,'predicted_per_second':0,'source':'keep'}}
 before=copy.deepcopy(value);assert replay.parse_strata_metrics(json.dumps(value))=={k:value[k] for k in ('usage','timings')} and value==before
 assert replay.parse_strata_metrics('{"usage":{},"timings":{}}')=={'usage':{},'timings':{}}
 assert replay.parse_strata_metrics('{"usage":{"total_tokens":18446744073709551616}}')=={'usage':{'total_tokens':2**64}}
@pytest.mark.parametrize('counter',[-1,True,False,1.,'1',None])
@pytest.mark.parametrize('field',['prompt_tokens','completion_tokens','total_tokens'])
def test_bad_usage_drops_only_usage(counter,field):
 value={'usage':{field:counter},'timings':{'predicted_ms':1.}};assert replay.parse_strata_metrics(json.dumps(value))=={'timings':value['timings']}
def test_inconsistent_complete_usage_is_dropped():assert replay.parse_strata_metrics('{"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":4}}')=={}
@pytest.mark.parametrize('counter',[-1,True,1.,'1',None])
@pytest.mark.parametrize('field',['prompt_n','predicted_n','cache_n'])
def test_bad_timing_counters_drop_only_timings(counter,field):
 value={'usage':{'total_tokens':0},'timings':{field:counter}};assert replay.parse_strata_metrics(json.dumps(value))=={'usage':value['usage']}
@pytest.mark.parametrize('value',[-1,True,'1',None,float('nan'),float('inf'),10**400])
@pytest.mark.parametrize('field',['prompt_ms','predicted_ms','predicted_per_second'])
def test_nonfinite_or_invalid_measurements_drop_only_timings(value,field):
 payload={'usage':{'total_tokens':0},'timings':{field:value}};assert replay.parse_strata_metrics(json.dumps(payload))=={'usage':payload['usage']}
@pytest.mark.parametrize('container',[None,[],0,'text'])
def test_non_object_metric_blocks_are_ignored(container):assert replay.parse_strata_metrics(json.dumps({'usage':container,'timings':container}))=={}

@pytest.mark.parametrize('field',['prompt_per_token_ms','prompt_per_second','predicted_per_token_ms'])
@pytest.mark.parametrize('value',[-1,True,float('nan'),10**400])
def test_every_promised_measurement_field_is_validated(field,value):
 payload={'usage':{'total_tokens':0},'timings':{field:value}}
 assert replay.parse_strata_metrics(json.dumps(payload))=={'usage':payload['usage']}
@pytest.mark.parametrize('field',['prompt_n','predicted_n','cache_n','prompt_ms','predicted_ms','prompt_per_token_ms','prompt_per_second','predicted_per_token_ms','predicted_per_second'])
def test_false_is_not_a_zero_measurement_or_counter(field):
 payload={'usage':{'total_tokens':0},'timings':{field:False}}
 assert replay.parse_strata_metrics(json.dumps(payload))=={'usage':payload['usage']}
