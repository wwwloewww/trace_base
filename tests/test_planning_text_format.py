import pytest
from dormant_kv.planning_text_format import PlanFormatError,parse_native_travel_plan

PLAN='''<plan>
**Budget Summary**:
Transportation: 100 RMB
Accommodation: 500 RMB
Meals: 80 RMB
Attractions & Tickets: 60 RMB
Other: 0 RMB
Total Estimated Budget: 740 RMB
Day 1:
Current City: from A to B
Accommodation: Hotel B，￥500/room/night
07:00-08:00 | travel_intercity_public | train G12，Station A - Station B，￥50/person
08:00-08:30 | buffer | arrival, collect bags
08:30-09:00 | travel_city | Station B - Hotel B，5km，30min，￥50
09:00-10:00 | hotel | check-in，Hotel B
10:00-12:00 | attraction | Museum（North, East），￥60/person
12:00-13:00 | meal | 午餐，Restaurant B，￥80/person
</plan>'''


def test_converts_all_official_activity_types_without_repairing_source_facts():
    result=parse_native_travel_plan(PLAN);day=result['daily_plans'][0]
    assert day['current_city']=='from A to B'
    assert day['accommodation']=={'name':'Hotel B','price_per_night':500}
    acts=day['activities'];assert len(acts)==6
    assert acts[0]['details']=={'mode':'train','number':'G12','from':'Station A','to':'Station B','cost':50}
    assert acts[1]['details']['description']=='arrival, collect bags'
    assert acts[4]['details']=={'name':'Museum（North, East）','cost':60}
    assert acts[5]['details']['meal_type']=='lunch'
    assert result['budget_summary']['total_estimated_budget']==740


def test_missing_prices_and_unrecognized_actions_are_rejected_instead_of_inferred():
    with pytest.raises(PlanFormatError):parse_native_travel_plan(PLAN.replace('Hotel B，￥500/room/night','Hotel B'))
    with pytest.raises(PlanFormatError):parse_native_travel_plan(PLAN.replace('| attraction |','| guessed_action |'))
    with pytest.raises(PlanFormatError):parse_native_travel_plan(PLAN.replace('￥60/person','￥60-100/person'))
    with pytest.raises(PlanFormatError):parse_native_travel_plan(PLAN.replace('</plan>','Additional invented activity\n</plan>'))


def test_dash_accommodation_omits_object_and_does_not_create_a_free_hotel():
    result=parse_native_travel_plan(PLAN.replace('Accommodation: Hotel B，￥500/room/night','Accommodation: -'))
    assert 'accommodation'not in result['daily_plans'][0]
    assert result['budget_summary']['accommodation']==500


def test_native_tag_and_explicit_budget_fields_are_required():
    with pytest.raises(PlanFormatError):parse_native_travel_plan(PLAN.replace('<plan>','').replace('</plan>',''))
    with pytest.raises(PlanFormatError):parse_native_travel_plan(PLAN.replace('Total Estimated Budget: 740 RMB\n',''))


def test_official_example_allows_budget_after_days_with_explanations_and_no_other():
    head,days=PLAN.split('Day 1:',1);budget=head.split('<plan>\n',1)[1].replace('Other: 0 RMB\n','')
    budget=budget.replace('Transportation: 100 RMB','Transportation: 100 RMB. Two explicitly stated fares.')
    converted=parse_native_travel_plan('<plan>\nDay 1:'+days.replace('</plan>','')+'\n'+budget+'</plan>')
    assert converted['budget_summary']['transportation']==100
    assert converted['budget_summary']['accommodation']==500
    assert 'other'not in converted['budget_summary']
    assert converted['daily_plans'][0]['accommodation']['name']=='Hotel B'
