import pytest
from experiments.small_models import lora_pilot as p

SETTINGS={'allow_material_analysis':True,'allow_task_commitment':False,'allow_personal_decision':False,'allow_sending':False}


def test_current_once_and_draft_never_becomes_sent_history():
    row={'messages':[{'role':'them','text':'帮我看看'},{'role':'me','text':'我还没看完'},{'role':'them','text':'谢谢，接着分析'}], 'draft':'已经全部处理好了'}
    view=p.inference_view(row,SETTINGS)
    assert view['current']['text']=='谢谢，接着分析'
    assert len(view['history'])==2
    assert '已经全部处理好了' not in str(view['history'])
    assert p.render_view(view).count('谢谢，接着分析')==1


def test_gold_source_and_request_state_cannot_leak_into_input():
    row={'messages':[{'role':'them','text':'谢谢'}],'draft':''}
    a=p.render_view(p.inference_view(row,SETTINGS))
    b=p.render_view(p.inference_view({**row,'allowed':[5],'internal_allowed':[5],'request_status':'pending','annotation':{'basis':'secret answer'},'source':'CPED'},SETTINGS))
    assert a==b
    assert 'secret answer' not in b and 'CPED' not in b


def test_strict_numeric_parser_does_not_default_invalid_to_other():
    assert p.parse_internal(' 5\n')['internal']==5
    for text in ['8','-1','15','{"label":5}','5 because task','']:
        assert p.parse_internal(text)['internal'] is None
    assert p.parse_internal('0',truncated=True)['error']=='truncated'


def test_family_or_original_dialogue_overlap_is_rejected():
    a={'id':'a','source':'CPED','original_dialogue_id':'d','family':'f'}
    b={'id':'b','source':'CPED','original_dialogue_id':'d','family':'g'}
    with pytest.raises(ValueError):p.assert_isolated([a],[b])
    with pytest.raises(ValueError):p.assert_isolated([a],[{**b,'original_dialogue_id':'x','family':'f'}])


def test_only_target_and_eos_have_loss_and_shifted_positions_are_exact():
    batch=p.answer_supervision([10,11,12],[50],99)
    assert batch['input_ids']==[10,11,12,50,99]
    assert batch['labels']==[-100,-100,-100,50,99]
    assert batch['logit_positions']==[2,3] and batch['targets']==[50,99]


def test_seed_budget_reserves_evaluation_and_never_spends_on_incomplete_seed():
    assert p.affordable_seeds(1000,training_seconds=300,evaluation_seconds=100,setup_seconds=20)==[11,29]
    assert p.affordable_seeds(700,training_seconds=300,evaluation_seconds=100,setup_seconds=20)==[11]
    assert p.affordable_seeds(419,training_seconds=300,evaluation_seconds=100,setup_seconds=20)==[]
