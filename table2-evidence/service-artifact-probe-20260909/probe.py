import urllib.request,concurrent.futures,json,time
from pathlib import Path
out=Path(__file__).parent
files=['shopping_final_0712.tar','shopping_admin_final_0719.tar','postmill-populated-exposed-withimg.tar','gitlab-populated-final-port8023.tar','wikipedia_en_all_maxi_2022-05.zim']
urls=[('website:'+f,'https://metis.lti.cs.cmu.edu/webarena-images/'+f) for f in files]
urls += [('map:'+f,'https://webarena-map-server-data.s3.us-east-2.amazonaws.com/'+f) for f in ['osm_tile_server.tar','nominatim_volumes.tar','osm_dump.tar','osrm_routing.tar']]
def probe(item):
 name,url=item;r={'name':name,'url':url}
 try:
  req=urllib.request.Request(url,headers={'Range':'bytes=0-4095','User-Agent':'WebArena-artifact-compatibility-check'})
  with urllib.request.urlopen(req,timeout=12) as f:
   b=f.read(4096);r.update(status=f.status,headers={k:v for k,v in f.headers.items() if k.lower() in ['content-length','content-range','content-type','etag','last-modified']},bytes_read=len(b))
   (out/(name.replace(':','_')+'.prefix')).write_bytes(b)
   if name.endswith('.tar'):r['first_tar_entry']=b[:100].split(b'\0')[0].decode('utf8','replace')
 except Exception as e:r['error']=str(e)
 return r
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as p:
 results=list(p.map(probe,urls))
(out/'probe-results.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
