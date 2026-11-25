/* Optional browser capabilities; no file-system or network authority is added. */
(function(){
  'use strict';
  function observeSize(element,callback){
    if(typeof window.ResizeObserver==='function'){var observer=new window.ResizeObserver(callback);observer.observe(element);return observer;}
    window.addEventListener('resize',callback);return {disconnect:function(){window.removeEventListener('resize',callback);}};
  }
  function openDialog(dialog){
    if(typeof dialog.showModal==='function'){dialog.showModal();return;}
    var previous=document.activeElement,backdrop=document.createElement('div'),form=dialog.querySelector('form');
    backdrop.className='compat-backdrop';backdrop.setAttribute('aria-hidden','true');document.body.appendChild(backdrop);
    dialog.classList.add('compat-dialog');dialog.setAttribute('open','');dialog.setAttribute('role','dialog');dialog.setAttribute('aria-modal','true');
    function focusable(){return Array.from(dialog.querySelectorAll('button:not([disabled]),input:not([disabled]),select:not([disabled]),textarea:not([disabled]),[tabindex="0"]')).filter(function(el){return !el.hidden&&el.getClientRects().length;});}
    function close(value){
      dialog.returnValue=value||'cancel';dialog.removeAttribute('open');dialog.removeAttribute('aria-modal');dialog.classList.remove('compat-dialog');backdrop.remove();
      document.removeEventListener('keydown',keys,true);form.removeEventListener('submit',submit);dialog.dispatchEvent(new Event('close'));
      if(previous&&previous.isConnected)previous.focus();
    }
    function keys(event){
      if(event.key==='Escape'){event.preventDefault();event.stopPropagation();if(dialog.dispatchEvent(new Event('cancel',{cancelable:true})))close('cancel');}
      if(event.key==='Tab'){
        var items=focusable(),first=items[0],last=items[items.length-1];if(!first)return;
        if(event.shiftKey&&(document.activeElement===first||!dialog.contains(document.activeElement))){event.preventDefault();last.focus();}
        else if(!event.shiftKey&&(document.activeElement===last||!dialog.contains(document.activeElement))){event.preventDefault();first.focus();}
      }
    }
    function submit(event){if(event.defaultPrevented)return;event.preventDefault();close(event.submitter?event.submitter.value:'cancel');}
    document.addEventListener('keydown',keys,true);form.addEventListener('submit',submit);
    var initial=dialog.querySelector('[autofocus]')||focusable()[0];if(initial)initial.focus();
  }
  function capabilities(){
    var ua=navigator.userAgent,match=ua.match(/Edg\/([\d.]+)/)||ua.match(/Chrome\/([\d.]+)/);
    return {browser:match?(ua.indexOf('Edg/')>=0?'Edge ':'Chrome ')+match[1]:'其他浏览器',filePicker:typeof window.showSaveFilePicker==='function',nativeDialog:typeof document.createElement('dialog').showModal==='function',resizeObserver:typeof window.ResizeObserver==='function',dynamicViewport:!!(window.CSS&&CSS.supports&&CSS.supports('height','100dvh'))};
  }
  window.OpticalCompat={observeSize:observeSize,openDialog:openDialog,capabilities:capabilities};
})();
