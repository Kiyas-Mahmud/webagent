import urllib.request,tarfile,json,hashlib,concurrent.futures
from pathlib import Path
out=Path(__file__).parent
ids={'shopping':'1gxXalk9O0p9eu1YkIJcmZta1nvvyAJpA','forum':'17Qpp1iu_mPqzgO_73Z9BnFjHrzmX9DGf','gitlab':'19W8qM0DPyRvWCLyQe0qtnCWAHGruolMR'}
sizes={r['name']:int(r['headers']['Content-Range'].split('/')[-1]) for r in json.loads((out/'drive-probes.json').read_text())}
def run(item):
 name,id=item;size=sizes[name];start=max(0,(size-2*1024*1024)//512*512);rows=[];configs={};manifest=None
 try:
  req=urllib.request.Request('https://drive.usercontent.google.com/download?id='+id+'&export=download&confirm=t',headers={'Range':f'bytes={start}-{size-1}'})
  with urllib.request.urlopen(req,timeout=20) as f:
   assert f.status==206;raw=f.read(size-start)
  for offset in range(0,len(raw)-512,512):
   try:m=tarfile.TarInfo.frombuf(raw[offset:offset+512],'utf-8','strict')
   except Exception:continue
   if m.isfile() and (m.name.endswith('.json') or m.name.endswith('/json')) and offset+512+m.size<=len(raw):
    b=raw[offset+512:offset+512+m.size]
    try:d=json.loads(b)
    except Exception:continue
    if m.name=='manifest.json':manifest=d
    elif isinstance(d,dict) and 'architecture' in d:configs[m.name]={'architecture':d['architecture'],'os':d.get('os'),'sha256':hashlib.sha256(b).hexdigest()}
  result={'service':name,'configs':configs,'manifest':manifest,'bytes_read':len(raw)}
 except Exception as e:result={'service':name,'error':str(e)}
 (out/(name+'-tail-identity.json')).write_text(json.dumps(result,indent=2));return result
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(run,ids.items()))
print(json.dumps(results,indent=2))
