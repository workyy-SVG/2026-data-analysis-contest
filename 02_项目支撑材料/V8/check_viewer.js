// Test the embedded offline state transitions without a browser or network.
const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const page=fs.readFileSync(process.argv[2] || __dirname+'/results/index.html','utf8');
const elements={};
const document={querySelector:key=>elements[key]??={items:[],add(x){this.items.push(x);this.value??=x.value;}}};
vm.runInNewContext(page.split('<script>')[1].split('</script>')[0],{document,Option:class{constructor(text,value){this.value=value;}}});
const p=elements['#plan'], n=elements['#count'];
assert.equal(p.items.length,6);
assert.equal(n.items.length,6);
for(const plan of p.items)for(const channel of n.items){
    p.value=plan.value;
    n.value=channel.value;
    n.onchange();
    assert.equal(elements['#rows'].innerHTML.split('<tr>').length,6);
    assert.match(elements['#stats'].innerHTML,/\d+\.\d\d%/);
    assert.doesNotMatch(elements['#stats'].innerHTML,/NaN|undefined/);
}
console.log('36 viewer states passed');
