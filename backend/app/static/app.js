const $=id=>document.getElementById(id)
const input=$('question'), form=$('form'), mainEl=$('main')
const askBtn=$('ask'), compareBtn=$('compare-btn')
const el=(tag,text='',cls='')=>{
 const x=document.createElement(tag)
 if(text!==null&&text!==undefined&&text!=='')x.textContent=String(text)
 if(cls)x.className=cls
 return x
}
const safeUrl=raw=>{
 if(typeof raw!=='string'||!raw.trim())return ''
 try{
  const u=new URL(raw.trim(),window.location.origin)
  return u.protocol==='https:'||u.protocol==='http:'?u.href:''
 }catch{return ''}
}
const formatMs=ms=>{
 if(typeof ms!=='number'||!Number.isFinite(ms)||ms<0)return '—'
 if(ms>=1000)return (ms/1000).toFixed(2).replace('.',',')+' s'
 return Math.round(ms)+' ms'
}
const classifyReason=(reason,hitCount)=>{
 const r=(typeof reason==='string'?reason:'').trim()
 if(r&&/(lỗi|loi|error|fail|exception|thiếu model|mất model|không có model|chưa tải|chưa sẵn sàng|missing|unavailable|not found|timeout|không thể)/i.test(r)){
  return 'error'
 }
 if(hitCount===0)return 'refuse'
 return r?'info':'ok'
}
const addExternalLink=(parent,rawUrl,label)=>{
 const href=safeUrl(rawUrl)
 if(!href)return
 const a=el('a',label)
 a.href=href;a.target='_blank';a.rel='noreferrer noopener'
 parent.append(a)
}

let recent=[], req, citation=''
const setBusy=(busy)=>{
 askBtn.disabled=busy
 compareBtn.disabled=busy
}
const setQuestion=q=>{input.value=q;$('counter').textContent=q.length+' / 650'}
const choose=q=>{setQuestion(q);form.requestSubmit()}
const clearView=()=>{
 $('welcome').hidden=$('suggest').hidden=true
 $('answers').hidden=$('compare').hidden=true
 $('compare-note').hidden=$('compare-error').hidden=true
 $('compare-note').textContent=$('compare-error').textContent=''
 $('compare-grid').replaceChildren()
 mainEl.classList.remove('wide')
}
const resetHome=()=>{
 req?.abort();req=null
 setQuestion('')
 $('welcome').hidden=$('suggest').hidden=false
 $('answers').hidden=$('compare').hidden=true
 $('state').textContent=''
 mainEl.classList.remove('wide')
 setBusy(false)
 input.focus({preventScroll:true})
 window.scrollTo(0,0)
}

for(const [label,q] of [
 ['Lao động','Thời gian thử việc tối đa là bao lâu?'],
 ['Doanh nghiệp','Công ty cổ phần cần tối thiểu bao nhiêu cổ đông?'],
 ['Dân sự','Điều kiện có hiệu lực của giao dịch dân sự là gì?']]){
 const b=el('button',''),title=el('strong',label)
 title.append(document.querySelector('#ask svg').cloneNode(true))
 b.append(title,q);b.onclick=()=>choose(q);document.querySelector('.grid').append(b)
}
function historyList(){
 $('history').hidden=!recent.length;$('recent').replaceChildren()
 for(const q of recent){const b=el('button',q);b.onclick=()=>choose(q);$('recent').append(b)}
}
$('clear').onclick=()=>{recent=[];historyList()}
$('about').onclick=()=>$('info').showModal()
$('close').onclick=()=>$('info').close()
$('compare-back').onclick=()=>{const q=input.value.trim();if(q.length>=3)runSearch(q);else resetHome()}
input.oninput=()=>{$('counter').textContent=input.value.length+' / 650'}
input.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();form.requestSubmit()}}
document.querySelector('.new').onclick=resetHome

function show(data){
 const sources=Array.isArray(data.sources)?data.sources:[]
 const {answer,mode}=data,first=sources[0]
 $('mode').textContent=({extract:'TRÍCH NGUYÊN VĂN',generated:'TỔNG HỢP BẰNG AI',empty:'CHƯA ĐỦ CĂN CỨ'})[mode]||'KẾT QUẢ TRA CỨU'
 $('heading').textContent=mode==='extract'&&first?first.title:mode==='generated'?'Nội dung tham khảo':'Hãy thử câu hỏi cụ thể hơn'
 $('answer').textContent=typeof answer==='string'?answer:''
 $('copy').hidden=!first;$('copy').textContent='Sao chép trích dẫn'
 $('sources').replaceChildren()
 $('refs').textContent=first?'ĐIỀU KHOẢN ĐỐI CHIẾU · '+sources.length:''
 citation=[$('answer').textContent,...sources.map((s,i)=>{
  const u=safeUrl(s.url)
  return '['+(i+1)+'] '+(s.title||'')+' • '+(s.number||'')+(u?' '+u:'')
 }),'Dữ liệu lưu trữ. Kiểm tra hiệu lực trước khi áp dụng.'].join('\n')
 sources.forEach((s,i)=>{
  const d=el('details',''), h=el('summary','['+(i+1)+'] '+(s.title||('Điều '+(s.article||'—'))))
  h.append(el('small',s.law||''),el('small','Trạng thái khi thu thập • '+(s.status||'Chưa rõ')))
  const text=el('div',s.text||s.excerpt||'','body');text.tabIndex=0
  d.append(h,text)
  addExternalLink(d,s.url,'Xem văn bản gốc ↗')
  $('sources').append(d)
 })
 mainEl.classList.remove('wide')
 $('compare').hidden=true
 $('answers').hidden=false
 $('state').textContent='Tìm kiếm trong '+formatMs(data.ms)+' · Dữ liệu lưu trữ, chưa xác minh hiệu lực hiện tại.'
}

function showCompare(query,data){
 const methods=Array.isArray(data&&data.methods)?data.methods:null
 const grid=$('compare-grid')
 grid.replaceChildren()
 $('compare-heading').textContent='“'+query+'”'
 mainEl.classList.add('wide')
 $('compare').hidden=false

 const note=typeof data?.note==='string'?data.note.trim():''
 if(note){
  $('compare-note').textContent=note
  $('compare-note').hidden=false
 }else{
  $('compare-note').hidden=true
 }

 if(!methods||methods.length===0){
  $('compare-error').textContent='Máy chủ không trả về danh sách phương pháp để so sánh.'
  $('compare-error').hidden=false
  $('state').textContent='Chưa có dữ liệu so sánh.'
  return
 }

 $('compare-error').hidden=true
 methods.forEach(m=>{
  const hits=Array.isArray(m&&m.hits)?m.hits:[]
  const reason=typeof m?.reason==='string'?m.reason.trim():''
  const stateKind=classifyReason(reason,hits.length)
  const card=el('article','','cmp-card cmp-card-'+stateKind)

  const head=el('div','','cmp-head')
  const titleRow=el('div','','cmp-title-row')
  titleRow.append(el('h3',m?.name||'Phương pháp không tên','cmp-name'))
  const timeChip=el('span',formatMs(m?.ms),'cmp-time')
  timeChip.title='Thời gian xử lý'
  titleRow.append(timeChip)

  const statusRow=el('div','','cmp-status-row')
  const badgeText=stateKind==='error'
   ?'Lỗi / thiếu mô hình'
   :stateKind==='refuse'
    ?'Từ chối / chưa đủ căn cứ'
    :hits.length+' kết quả'
  statusRow.append(el('span',badgeText,'cmp-badge cmp-badge-'+stateKind))
  head.append(titleRow,statusRow)
  card.append(head)

  if(reason){
   const rCls=stateKind==='error'
    ?'cmp-alert cmp-error'
    :stateKind==='refuse'
     ?'cmp-alert cmp-refuse'
     :'cmp-alert cmp-info'
   const rLabel=stateKind==='error'
    ?'Lý do lỗi: '
    :stateKind==='refuse'
     ?'Lý do từ chối: '
     :'Ghi chú: '
   const box=el('div','',rCls)
   box.append(el('strong',rLabel),document.createTextNode(reason))
   card.append(box)
  }

  if(hits.length===0){
   if(!reason){
    card.append(el('p','Không tìm thấy căn cứ phù hợp.','cmp-empty'))
   }
  }else{
   const list=el('ol','','cmp-hits')
   hits.forEach((h,idx)=>{
    const item=el('li','','cmp-hit')
    const top=el('div','','cmp-hit-top')
    top.append(el('span','#'+(idx+1),'cmp-rank'))
    const heading=h?.title||(h?.article?'Điều '+h.article:'Điều khoản không rõ')
    top.append(el('span',heading,'cmp-hit-title'))
    item.append(top)

    const metaParts=[]
    if(h?.number)metaParts.push(h.number)
    if(h?.article)metaParts.push('Điều '+h.article)
    if(h?.issued)metaParts.push(h.issued)
    if(h?.status)metaParts.push(h.status)
    if(metaParts.length){
     item.append(el('div',metaParts.join(' · '),'cmp-meta'))
    }
    if(h?.law){
     item.append(el('div',h.law,'cmp-law'))
    }

    const excerpt=typeof h?.excerpt==='string'&&h.excerpt.trim()
     ?h.excerpt
     :(typeof h?.text==='string'?h.text:'')
    if(excerpt){
     item.append(el('div',excerpt,'cmp-excerpt'))
    }

    if(typeof h?.text==='string'&&h.text.trim()&&h.text.trim()!==excerpt.trim()){
     const full=el('details','','cmp-full')
     full.append(el('summary','Xem nguyên văn'))
     const body=el('div',h.text,'body');body.tabIndex=0
     full.append(body)
     item.append(full)
    }

    const foot=el('div','','cmp-hit-foot')
    addExternalLink(foot,h?.url,'Mở văn bản gốc ↗')
    if(foot.childNodes.length)item.append(foot)
    list.append(item)
   })
   card.append(list)
  }

  grid.append(card)
 })

 const colCount=methods.length
 grid.dataset.cols=String(Math.min(Math.max(colCount,1),3))
 const errCount=methods.filter(m=>{
  const hits=Array.isArray(m&&m.hits)?m.hits:[]
  return classifyReason(m?.reason,hits.length)==='error'
 }).length
 const refuseCount=methods.filter(m=>{
  const hits=Array.isArray(m&&m.hits)?m.hits:[]
  return classifyReason(m?.reason,hits.length)==='refuse'
 }).length
 const summary=['Đã so sánh '+colCount+' phương pháp']
 if(refuseCount)summary.push(refuseCount+' từ chối')
 if(errCount)summary.push(errCount+' lỗi')
 summary.push('Dữ liệu lưu trữ, chưa xác minh hiệu lực hiện tại.')
 $('state').textContent=summary.join(' · ')
}

function showCompareFailure(query,message){
 mainEl.classList.add('wide')
 $('compare-heading').textContent='“'+query+'”'
 $('compare-grid').replaceChildren()
 $('compare-note').hidden=true
 $('compare-error').textContent=message
 $('compare-error').hidden=false
 $('compare').hidden=false
 $('state').textContent=message
}

async function runSearch(q){
 req?.abort();const current=req=new AbortController()
 const timer=setTimeout(()=>current.abort(),35000)
 clearView()
 setBusy(true);$('state').textContent='Đang tìm trong kho văn bản…'
 try{
  const r=await fetch('/api/chat',{
   method:'POST',
   headers:{'Content-Type':'application/json'},
   body:JSON.stringify({question:q}),
   signal:current.signal
  })
  if(!r.ok)throw Error()
  const data=await r.json()
  if(req!==current)return
  show(data)
  recent=[q,...recent.filter(t=>t!==q)].slice(0,5);historyList()
 }catch{
  if(req===current)$('state').textContent='Không thể tra cứu. Kiểm tra kết nối rồi thử lại.'
 }finally{
  clearTimeout(timer)
  if(req===current)setBusy(false)
 }
}

async function runCompare(q){
 req?.abort();const current=req=new AbortController()
 const timer=setTimeout(()=>current.abort(),90000)
 clearView()
 setBusy(true);$('state').textContent='Đang so sánh song song các phương pháp truy xuất…'
 try{
  const r=await fetch('/compare',{
   method:'POST',
   headers:{'Content-Type':'application/json'},
   body:JSON.stringify({query:q}),
   signal:current.signal
  })
  const raw=await r.text()
  let payload=null
  try{payload=raw?JSON.parse(raw):null}catch{payload=null}
  if(req!==current)return
  if(!r.ok){
   let detail=''
   if(typeof payload?.detail==='string')detail=payload.detail
   else if(r.status===404||r.status===501)detail='Endpoint so sánh /compare chưa khả dụng trên máy chủ.'
   else if(r.status===503)detail='Mô hình hoặc dịch vụ so sánh hiện chưa sẵn sàng.'
   else detail='Không thể so sánh (HTTP '+r.status+').'
   showCompareFailure(q,detail)
   return
  }
  if(!payload||typeof payload!=='object'){
   showCompareFailure(q,'Phản hồi /compare không đúng định dạng JSON.')
   return
  }
  showCompare(q,payload)
  recent=[q,...recent.filter(t=>t!==q)].slice(0,5);historyList()
 }catch(err){
  if(req!==current)return
  const msg=err&&err.name==='AbortError'
   ?'Quá thời gian chờ phản hồi so sánh. Vui lòng thử lại.'
   :'Không thể kết nối tới endpoint /compare. Kiểm tra máy chủ rồi thử lại.'
  showCompareFailure(q,msg)
 }finally{
  clearTimeout(timer)
  if(req===current)setBusy(false)
 }
}

$('copy').onclick=async()=>{
 try{await navigator.clipboard.writeText(citation);$('copy').textContent='Đã sao chép'}
 catch{$('copy').textContent='Trình duyệt chặn sao chép'}
}

form.onsubmit=e=>{
 e.preventDefault()
 const q=input.value.trim()
 if(q.length<3){$('state').textContent='Vui lòng nhập ít nhất 3 ký tự.';return}
 runSearch(q)
}

compareBtn.onclick=()=>{
 const q=input.value.trim()
 if(q.length<3){$('state').textContent='Vui lòng nhập ít nhất 3 ký tự để so sánh.';input.focus();return}
 runCompare(q)
}

fetch('/health').then(r=>r.json()).then(d=>{
 $('numbers').textContent=d.articles.toLocaleString('vi-VN')+' mục điều luật · '+d.documents+' mã văn bản'
 $('summary').textContent=$('numbers').textContent+' từ bộ dữ liệu dự thi R2AI.'
 $('privacy').textContent=d.generation?'Đã bật Gemini. Câu hỏi và đoạn nguồn có thể gửi đến Google. Không nhập thông tin cá nhân.':'Chế độ cục bộ. Câu hỏi không gửi tới dịch vụ AI bên ngoài.'
 if(d.generation)$('state').textContent=$('privacy').textContent
}).catch(()=>{$('state').textContent='Máy chủ chưa sẵn sàng.'})
