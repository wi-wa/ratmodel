// Smoke test of viz/index.html without a browser: fake DOM + fake server. usage: extract the page <script> to page.js, then node scripts/page_test.js page.js (from the project dir)
const fs=require('fs');
function El(tag,id){this.tagName=(tag||'div').toUpperCase();this.id=id;this.children=[];this.style={};this._t='';this.className='';this.value='';this.disabled=false;this.parentNode=null;
 const cl=new Set(),self=this;this.classList={add:c=>cl.add(c),remove:c=>cl.delete(c),toggle:(c,on)=>{on=on===undefined?!cl.has(c):on;on?cl.add(c):cl.delete(c);return on},contains:c=>cl.has(c)};this._cl=cl;this._ev={};}
El.prototype.appendChild=function(c){if(c._frag){c.children.forEach(k=>this.appendChild(k));return c}this.children.push(c);c.parentNode=this;return c};
El.prototype.prepend=function(c){this.children.unshift(c)};
El.prototype.addEventListener=function(t,f){(this._ev[t]=this._ev[t]||[]).push(f)};
El.prototype.getContext=function(){return {}};El.prototype.querySelectorAll=function(){return []};El.prototype.querySelector=function(){return null};
El.prototype.resize=function(){};El.prototype.focus=function(){};
Object.defineProperty(El.prototype,'innerHTML',{set(v){this.children=[]},get(){return ''}});
Object.defineProperty(El.prototype,'textContent',{set(v){this._t=String(v);this.children=[]},get(){return this._t+this.children.map(c=>c.textContent).join('')}});
const ids={};
global.document={getElementById:id=>ids[id]||(ids[id]=new El('div',id)),createElement:t=>new El(t),createDocumentFragment:()=>{const e=new El('frag');e._frag=true;return e},body:new El('body')};
const winEv={};global.addEventListener=(t,f)=>(winEv[t]=winEv[t]||[]).push(f);
global.location={hostname:'h',hash:''};global.scrollTo=()=>{};global.innerWidth=1000;
global.window={};global.localStorage={};global.Chart=function(){this.data={datasets:[{}]};this.update=()=>{};this.resize=()=>{}};
const TT=JSON.parse(fs.readFileSync('viz/tokens.json'));const idx=TT[0][0],n=TT[0][1].length,nr=TT[0][2];
const pred=Array.from({length:n},(_,k)=>k===5||k===nr+3?0.95:0.2);const posted=[];
global.fetch=(url,opt)=>{const ok=b=>Promise.resolve({ok:true,status:200,json:()=>Promise.resolve(b)});
 if(url==='tokens.json')return ok(TT);
 if(url.endsWith('/labels'))return ok({labels:{},neg:{},emb:TT.map(t=>t[0])});
 if(url.endsWith('/train'))return ok({job:null,defaults:{h:[16],lr:[0.01]}});
 if(url.includes('/predict'))return ok({p:pred});
 if(url.endsWith('/label')){const b=JSON.parse(opt.body);posted.push(b);return ok({pos:b.on?b.pos:[],neg:[]})}
 if(url.endsWith('/worker'))return ok({state:'asleep'});
 return ok({})};
eval(fs.readFileSync(process.argv[2],'utf8'));
const tick=()=>new Promise(r=>setTimeout(r,50));
process.on('unhandledRejection',e=>console.log('REJECT',e));(async()=>{await tick();await tick();console.log('grid squares',ids.g.children.length,'err',JSON.stringify(ids.err.textContent),'body',document.body.children.length);
 location.hash='#'+idx;winEv.hashchange.forEach(f=>f());
 const x=ids.x,t=ids.t,SPN=[];const walk=e=>{if(e._k!==undefined)SPN.push(e);e.children.forEach(walk)};walk(x);
 console.log('trace',idx,'view display',t.style.display,'| x blocks',x.children.map(c=>c.tagName+(c.className?'.'+c.className:'')).join(' '),'| token spans',SPN.length,'of',n,'(reasoning',nr+')');
 ids.bp.onclick();await tick();
 const red=SPN.filter(s=>s.style.background==='#e00').map(s=>s._k);
 console.log('prediction on:',ids.bp._cl.has('on'),'red tokens',red.length,'| first red sentence:',JSON.stringify(red.filter(k=>k<nr).map(k=>TT[0][1][k]).join('')),'| answer red:',JSON.stringify(red.filter(k=>k>=nr).map(k=>TT[0][1][k]).join('')));
 x._ev.click.forEach(f=>f({target:SPN[nr+1],shiftKey:false}));await tick();
 console.log('label click on answer token ->',JSON.stringify(posted[0]),'| span marked',SPN[nr+1]._cl.has('s'),'| errors:',JSON.stringify(ids.err.textContent));
})();
