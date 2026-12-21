"""Add static A/B profile-similarity figures to existing HTML without changing its results."""
import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from ntk_profile_similarity import TASKS,make_comparisons,insert_section

ROOT=Path(__file__).resolve().parents[1]


class ExistingData(HTMLParser):
    def __init__(self):super().__init__();self.cells=[];self.images=[];self.current=None
    def handle_starttag(self,t,a):
        if t=='td':self.current=[]
        if t=='img':self.images.append(dict(a).get('src'))
    def handle_data(self,d):
        if self.current is not None:self.current.append(d)
    def handle_endtag(self,t):
        if t=='td' and self.current is not None:
            self.cells.append(''.join(self.current));self.current=None


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    pairs={}
    snapshot=args.output/'progress_snapshot.json'
    old=json.loads(snapshot.read_text()).get('pairs',{}) if snapshot.exists() else {}
    for arch in ['vitb16','vitl14']:
        for task in TASKS:
            cache=args.output/'progress_cache'/f'{arch}_{task}.json'
            pairs[f'{arch}/{task}']=json.loads(cache.read_text()) if cache.exists() else old.get(f'{arch}/{task}',{})
    result=make_comparisons(pairs,args.output)
    destinations=[ROOT/'results/analisi_NTK_con_tabelle_e_risultati.html',
        ROOT/'results/analisi_residui_NTK_risultati_disponibili.html',
        args.output/'results_readable.html',args.output/'index.html']
    for path in destinations:
        if not path.exists():continue
        original=path.read_text();updated=insert_section(original,result)
        strip=lambda text:re.sub(r'<section id="profile-similarity".*?</section>','',text,flags=re.S)
        before=ExistingData();before.feed(strip(original))
        after=ExistingData();after.feed(strip(updated))
        assert before.cells==after.cells and before.images==after.images
        assert updated.count('id="profile-similarity"')==1
        tmp=path.with_suffix('.tmp');tmp.write_text(updated);tmp.replace(path)
        print('UPDATED',path,flush=True)
    for row in result['rows']:
        if row['subset']=='full':
            print(row['task'],row['status'],{k:round(v['similarity'],4) for k,v in row['metrics'].items()},row['reason'],flush=True)

if __name__=='__main__':main()
