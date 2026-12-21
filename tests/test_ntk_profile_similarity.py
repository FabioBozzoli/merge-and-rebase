import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ntk_profile_similarity import normalized_depth_mass,distribution_similarity,compare,insert_section,TASKS


def test_mass_preservation_and_relative_depth_alignment():
    coarse=[float(i+1) for i in range(12)]+[4.]
    fine=[part for value in coarse[:-1] for part in [value/2,value/2]]+[coarse[-1]]
    a,b=normalized_depth_mass(coarse),normalized_depth_mass(fine)
    assert sum(a)==pytest.approx(1.) and sum(b)==pytest.approx(1.)
    assert a==pytest.approx(b)
    assert a[-1]==pytest.approx(4/sum(coarse))
    assert distribution_similarity(a,b)==pytest.approx(1.,abs=1e-7)
    assert normalized_depth_mass([0.]*13) is None


def test_similarity_endpoints_symmetry_and_scale_invariance():
    assert distribution_similarity([1.,0.],[1.,0.])==1.
    assert distribution_similarity([1.,0.],[0.,1.])==0.
    p,q=[.2,.3,.5],[.4,.4,.2]
    assert distribution_similarity(p,q)==pytest.approx(distribution_similarity(q,p))
    assert 0<distribution_similarity(p,q)<1
    assert normalized_depth_mass([1.]*13)==pytest.approx(normalized_depth_mass([100.]*13))


def pairs():
    output={}
    for arch,n in [('vitb16',13),('vitl14',25)]:
        output[arch+'/Cars']=dict(state='complete',test_fingerprint='same',views={'full':dict(
            complete=True,n=2,test_indices=[0,1],metrics={
                k:dict(mean=[1.]*(n-1)+[.1]) for k in ['contribution.feature.l2','contribution.logits.l2']})})
    return output


def test_same_samples_required_and_validation_is_not_waived():
    p=pairs();r=compare(p,'Cars','full');assert r['status']=='validated' and r['metrics']
    p['vitl14/Cars']['state']='validation_failed'
    assert compare(p,'Cars','full')['status']=='provisional'
    p['vitl14/Cars']['views']['full']['test_indices']=[1,2]
    r=compare(p,'Cars','full');assert r['status']=='unavailable' and not r['metrics']
    assert compare(p,'SVHN','full',exclude_svhn=True)['status']=='unavailable'


def test_static_section_preserves_existing_content_and_is_idempotent():
    result=dict(rows=[compare(pairs(),task,subset) for task in TASKS for subset in ['full','1','2','5','10','20']],charts={})
    page='<html><main><p>original numbers 1.234</p><section id="metric-guide"></section></main></html>'
    updated=insert_section(page,result)
    assert 'original numbers 1.234' in updated
    assert 'Jensen' in updated and 'non una misura diretta' in updated
    assert updated.count('id="profile-similarity"')==1
    assert insert_section(updated,result)==updated


def test_explicit_block_mapping_percentage_conservation_and_difference_direction():
    from ntk_profile_similarity import block_distribution_rows,distribution_limits,distribution_table
    row=compare(pairs(),'Cars','full')
    blocks=block_distribution_rows(row)
    assert len(blocks)==13
    assert blocks[0]['block_a']=='0 + stem' and blocks[0]['block_b']=='0–1 + stem'
    assert blocks[11]['block_a']=='11' and blocks[11]['block_b']=='22–23'
    assert blocks[12]['block_a']==blocks[12]['block_b']=='ln_post + proj'
    for space in ['feature','logits']:
        assert sum(b[space+'_a_pct'] for b in blocks)==pytest.approx(100.)
        assert sum(b[space+'_b_pct'] for b in blocks)==pytest.approx(100.)
        assert sum(b[space+'_delta_pp'] for b in blocks)==pytest.approx(0.,abs=1e-10)
        for b in blocks:
            assert b[space+'_delta_pp']==pytest.approx(b[space+'_b_pct']-b[space+'_a_pct'])
    table=distribution_table(row,*distribution_limits([row]))
    assert '<td style=' in table and 'Δ feature (pp)' in table and '22–23' in table
    assert '100,00' in table
    assert block_distribution_rows(dict(metrics={}))==[]
