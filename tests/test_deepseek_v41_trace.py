import json
import pytest
from tools.deepseek_v41_trace import summarize

def graph(s,p):return dict(scheduler=s,**{'pass':p},event='graph',host_schedule_ns=1000000,physical_read_bytes=0,splits=1)
def route(s,p,e,mask=True):
 r=dict(scheduler=s,**{'pass':p},event='route',layer=4,tokens=1,top_k=1,experts=[e],at_ns=3000000)
 if mask:r['resident_masks']=[0]
 return r
def prediction(s,p,e,mask=True):
 r=dict(scheduler=s,**{'pass':p},event='prediction',layer=4,experts=[e],at_ns=1000000)
 if mask:r['resident_masks']=[0]
 return r
def report(tmp_path,events):
 p=tmp_path/'trace.jsonl';p.write_text(''.join(json.dumps(e)+'\n' for e in events));return summarize(p)

def test_temporal_predictions_do_not_cross_scheduler_identity(tmp_path):
 events=[]
 for s,p,e in [('A',0,1),('B',0,9),('A',1,1),('B',1,9)]:events += [route(s,p,e),graph(s,p)]
 r=report(tmp_path,events);last=r['past_only_predictions']['last']
 assert (last['predicted'],last['matches'],last['actual'])==(2,2,4)
 assert last['precision']==1 and last['recall']==.5
 assert r['past_only_predictions']['frequency']['matches']==2
 assert [(p['scheduler'],p['pass']) for p in r['passes']]==[('A',0),('B',0),('A',1),('B',1)]
 assert r['decode_calls']==4 and r['decode_totals']['host_schedule_ns']==4000000

@pytest.mark.parametrize('route_mask,prediction_mask',[(False,False),(False,True),(True,False)])
def test_legacy_masks_keep_ordinary_prediction_counts_without_claiming_miss_rates(tmp_path,route_mask,prediction_mask):
 r=report(tmp_path,[prediction('A',0,2,prediction_mask),route('A',0,2,route_mask),graph('A',0)])
 assert r['early_router']['matches']==1 and r['early_router']['precision']==1
 assert r['early_router']['miss_precision'] is None and r['early_router']['miss_recall'] is None
 assert r['early_router']['median_lead_ms']==2
 assert r['residency_recorded'] is route_mask

def test_incomplete_groups_do_not_taint_completed_group_residency(tmp_path):
 r=report(tmp_path,[route('unused',0,2,False),prediction('A',0,2),route('A',0,2),graph('A',0)])
 assert r['residency_recorded'] is True and r['graph_calls']==1
 assert r['early_router']['miss_precision']==1 and r['early_router']['miss_recall']==1

def test_recorded_miss_and_stage_metrics_remain_unchanged(tmp_path):
 stage=dict(scheduler='A',**{'pass':0},event='stage',layer=4,elapsed_ns=12,route_wait_ns=2,lease_wait_ns=3,transfer_submit_ns=4,transfer_wait_ns=5,h2d_bytes=64)
 r=report(tmp_path,[prediction('A',0,2),route('A',0,2),stage,graph('A',0)])
 assert r['early_router']['miss_recall']==1
 assert r['decode_totals']['stage_elapsed_ns']==12 and r['decode_totals']['stage_h2d_bytes']==64
 assert r['decode_layers']['4']['lease_wait_ns']==3

def test_empty_trace_remains_a_valid_empty_report(tmp_path):
 r=report(tmp_path,[]);assert r['passes']==[] and r['decode_calls']==0 and r['decode_mean']=={}


import json
from tools.deepseek_v41_trace import summarize

def events(p,mask=True,missing_prediction=False):
 route=dict(scheduler='A',**{'pass':p},event='route',layer=4,tokens=1,top_k=1,experts=[2],resident_masks=[7 if mask else 0],at_ns=3000000)
 pred=dict(scheduler='A',**{'pass':p},event='prediction',layer=4,experts=[2],at_ns=1000000)
 if not missing_prediction:pred['resident_masks']=[7 if mask else 0]
 graph=dict(scheduler='A',**{'pass':p},event='graph',host_schedule_ns=1,physical_read_bytes=0,splits=1)
 return [pred,route,graph]
def summarize_events(tmp_path,rows):
 p=tmp_path/'review.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rows));return summarize(p)
def test_known_zero_misses_remain_measured_zero(tmp_path):
 r=summarize_events(tmp_path,events(0))
 assert r['early_router']['miss_precision']==0 and r['early_router']['miss_recall']==0
def test_mixed_known_and_unknown_predictions_do_not_claim_complete_miss_rates(tmp_path):
 r=summarize_events(tmp_path,events(0,False)+events(1,False,True))
 assert r['early_router']['miss_precision'] is None and r['early_router']['miss_recall'] is None
 assert r['early_router']['matches']==2 and r['residency_recorded'] is True
