"""Verify actual bundle inference vs accepted Step 7 results, without Qt."""
import csv,json,sys
from pathlib import Path
from nmt_studio import engine
root=Path(__file__).resolve().parent
engine.initialize(Path(sys.argv[1]) if len(sys.argv)>1 else root/'model_bundle','cpu',1)
checks=[]
with (root/'nmt_studio/evaluation/smoke_test_predictions.csv').open(encoding='utf-8-sig',newline='') as f:
    for row in csv.DictReader(f):
        got=engine.translate(row['model'],row['source_en'],60)
        ok=got['generated_ids']==json.loads(row['generated_ids']) and got['translation_de']==row['translation_de']
        checks.append(ok);print('PASS' if ok else 'FAIL',row['model'],row['source_en'],repr(got['translation_de']))
print(f'{sum(checks)}/{len(checks)} matches')
raise SystemExit(0 if len(checks)==24 and all(checks) else 1)
