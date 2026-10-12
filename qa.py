import argparse
from decimal import Decimal, InvalidOperation
import concurrent.futures
import json
from pathlib import Path
import re
import time
import urllib.request

parser=argparse.ArgumentParser()
parser.add_argument('--output', required=True)
parser.add_argument('--startup-log')
parser.add_argument('--answer-prefix', action='store_true')
parser.add_argument('--base-url', default='http://127.0.0.1:31080')
parser.add_argument('--model', default='/data1/models/DeepSeek-V4.1-Flash')
parser.add_argument('--cases')
parser.add_argument('--concurrency', type=int, default=8)
parser.add_argument('--repeat', type=int, default=1)
args=parser.parse_args()
out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
if args.startup_log:
    for _ in range(180):
        if 'The server is fired up and ready to roll!' in Path(args.startup_log).read_text(): break
        time.sleep(2)
    else: raise RuntimeError('startup did not complete')
math=[('17 * 23','391'),('125 * 48','6000'),('987 - 456','531'),('144 / 12','12'),('7 squared + 9 squared','130'),('2 to the power of 10','1024'),('35 percent of 240','84'),('(125 - 37) * 6','528'),('3/4 + 5/8, as a decimal','1.375'),('Solve 3*x + 7 = 52 for x','15'),('the mean of 12, 18, and 24','18'),('15 * 3.2','48'),('7 + 8 * 6','55'),('36 / 4 + 5 * 3','24'),('1.2 * 0.5','0.6'),('the area of a rectangle of length 13 and width 9','117')]
capitals=[('France',['Paris']),('Japan',['Tokyo']),('China',['Beijing']),('Germany',['Berlin']),('Italy',['Rome']),('Spain',['Madrid']),('United Kingdom',['London']),('Canada',['Ottawa']),('Australia',['Canberra']),('Brazil',['Brasilia','Brasília']),('Turkey',['Ankara']),('Egypt',['Cairo']),('Kenya',['Nairobi']),('Argentina',['Buenos Aires']),('Russia',['Moscow']),('United States',['Washington, D.C.','Washington DC','Washington D.C.','Washington'])]
cases=[]
for i,(q,a) in enumerate(math): cases.append({'id':f'math-{i:02d}','category':'math','question':f'Calculate {q}.','answers':[a]})
for i,(country,answers) in enumerate(capitals): cases.append({'id':f'capital-{i:02d}','category':'capital','question':f'What is the capital city of {country}?','answers':answers})
if args.cases: cases=json.loads(Path(args.cases).read_text())
(out/'cases.json').write_text(json.dumps(cases,indent=2,ensure_ascii=False))
base=args.base_url.rstrip('/')
with urllib.request.urlopen(base+'/server_info',timeout=10) as response: info=json.load(response)
(out/'server-info.json').write_text(json.dumps(info,indent=2))
def save_metrics(name):
    try:
        with urllib.request.urlopen(base+'/metrics',timeout=10) as response: data=response.read()
        (out/name).write_bytes(data)
    except Exception as e:
        (out/name).write_text(str(e))
save_metrics('metrics-before.txt')
def normalize(s):
    s=s.strip().strip('`').strip()
    s=re.sub(r'^\\boxed\{(.*?)\}$',r'\1',s)
    return re.sub(r'[\s.,，。$]','',s).casefold()
def run(case,index,phase):
    rank=index%8
    payload={'model':args.model,'messages':[{'role':'system','content':'Answer accurately. Return only the final answer: a number for math, or an English city name for capital questions. No explanation.'},{'role':'user','content':case['question']}],'temperature':0,'top_p':1,'max_tokens':64,'chat_template_kwargs':{'thinking':False},'routed_dp_rank':rank,'return_meta_info':True}
    if args.answer_prefix:
        payload['messages'][0]['content']='Answer accurately. Always use exactly this format: The final answer is <answer>. Use a number for math, or an English city name for capital questions. No explanation.'
    request=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    start=time.monotonic()
    with urllib.request.urlopen(request,timeout=240) as response: result=json.load(response)
    answer=result['choices'][0]['message'].get('content') or ''
    graded_answer=answer
    prefix_ok=True
    if args.answer_prefix:
        match=re.search(r'(?:^|\n)\s*The final answer is\s+([^\n]+?)\s*$',answer,flags=re.DOTALL)
        prefix_ok=match is not None
        graded_answer=match.group(1).rstrip('.') if match else answer
    if case['category']=='math':
        try:
            value=graded_answer.strip().strip('`$').strip().rstrip('。').replace(',','')
            correct=Decimal(value)==Decimal(case['answers'][0])
        except InvalidOperation:
            correct=False
    else:
        correct=normalize(graded_answer) in {normalize(a) for a in case['answers']}
    correct=correct and prefix_ok
    actual_rank=result['choices'][0]['meta_info']['dp_rank']
    assert actual_rank==rank,(actual_rank,rank)
    return {'case':case['id'],'category':case['category'],'phase':phase,'requested_rank':rank,'actual_rank':actual_rank,'correct':correct,'answer':answer,'graded_answer':graded_answer,'prefix_ok':prefix_ok,'expected':case['answers'],'elapsed_seconds':time.monotonic()-start,'response':result}
rows=[]
with (out/'responses.jsonl').open('w') as record:
    def save(row):
        rows.append(row);record.write(json.dumps(row,ensure_ascii=False)+'\n');record.flush()
        print(row['phase'],row['case'],'PASS' if row['correct'] else 'FAIL',repr(row['answer']),flush=True)
    for i,case in enumerate(cases): save(run(case,i,'sequential'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures=[pool.submit(run,case,i,f'concurrent{args.concurrency}') for i,case in enumerate(cases * args.repeat)]
        for future in concurrent.futures.as_completed(futures): save(future.result())
save_metrics('metrics-after.txt')
summary={'total':len(rows),'correct':sum(r['correct'] for r in rows),'breakdown':{},'failures':[{'case':r['case'],'phase':r['phase'],'answer':r['answer'],'expected':r['expected']} for r in rows if not r['correct']]}
for phase in ('sequential',f'concurrent{args.concurrency}'):
    for category in ('math','capital'):
        selected=[r for r in rows if r['phase']==phase and r['category']==category]
        summary['breakdown'][f'{phase}/{category}']={'total':len(selected),'correct':sum(r['correct'] for r in selected)}
(out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)

assert summary['correct'] == summary['total'], summary['failures']
