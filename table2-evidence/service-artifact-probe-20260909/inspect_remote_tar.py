import urllib.request,tarfile,json,concurrent.futures,hashlib
from pathlib import Path
out=Path(__file__).parent
ids={'shopping':'1gxXalk9O0p9eu1YkIJcmZta1nvvyAJpA','admin':'1See0ZhJRw0WTTL9y8hFlgaduwPZ_nGfd','forum':'17Qpp1iu_mPqzgO_73Z9BnFjHrzmX9DGf','gitlab':'19W8qM0DPyRvWCLyQe0qtnCWAHGruolMR'}
sizes={r['name']:int(r['headers']['Content-Range'].split('/')[-1]) for r in json.loads((out/'drive-probes.json').read_text())}
def inspect(item):
 name,id=item;total=sizes[name];cache=(out/(name+'-drive.prefix')).read_bytes();base=0;requests=0;downloaded=0;rows=[];configs={};manifest=None;pos=0;pax={}
 def read(offset,length):
  nonlocal cache,base,requests,downloaded
  if not(base<=offset and offset+length<=base+len(cache)):
   if requests>=100:raise RuntimeError('bounded request limit')
   end=min(total-1,offset+max(65536,length)-1)
   req=urllib.request.Request('https://drive.usercontent.google.com/download?id='+id+'&export=download&confirm=t',headers={'Range':f'bytes={offset}-{end}'})
   with urllib.request.urlopen(req,timeout=15) as f:
    if f.status!=206 or f.headers.get('Content-Range')!=f'bytes {offset}-{end}/{total}':raise RuntimeError('range not honored')
    cache=f.read(end-offset+1);base=offset;requests+=1;downloaded+=len(cache)
  return cache[offset-base:offset-base+length]
 result={'service':name,'archive_bytes':total}
 try:
  for _ in range(400):
   buf=read(pos,512)
   if buf==bytes(512):break
   m=tarfile.TarInfo.frombuf(buf,'utf-8','strict')
   if m.type in (tarfile.XHDTYPE,tarfile.XGLTYPE):
    b=read(pos+512,m.size);i=0
    while i<len(b):
     j=b.index(b' ',i);n=int(b[i:j]);k,v=b[j+1:i+n-1].split(b'=',1);pax[k.decode()]=v.decode();i+=n
    pos+=512+((m.size+511)//512)*512;continue
   if 'size' in pax:m.size=int(pax['size'])
   if 'path' in pax:m.name=pax['path']
   pax={}
   rows.append({'name':m.name,'size':m.size,'offset':pos})
   if m.isfile() and m.size<2097152 and (m.name.endswith('.json') or m.name=='manifest.json'):
    raw=read(pos+512,m.size);d=json.loads(raw)
    if m.name=='manifest.json':manifest=d
    elif isinstance(d,dict) and d.get('architecture'):
     configs[m.name]={'sha256':hashlib.sha256(raw).hexdigest(),'architecture':d['architecture'],'os':d.get('os')}
   pos+=512+((m.size+511)//512)*512
  result.update(entries=rows,configs=configs,manifest=manifest,method='PAX-aware outer Docker tar headers only')
  if manifest:result['selected_configs']=[configs[x['Config']] for x in manifest]
 except Exception as e:result['error']=str(e)
 result.update(range_requests=requests,bytes_read=downloaded+65536)
 (out/(name+'-archive-inventory.json')).write_text(json.dumps(result,indent=2))
 return {k:v for k,v in result.items() if k not in ['entries','manifest','configs']}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as p:results=list(p.map(inspect,ids.items()))
(out/'official-archive-summary.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
