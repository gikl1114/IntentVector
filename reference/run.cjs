// The Python wrapper supplies little-endian float32 arrays in a temporary folder.
const fs = require('node:fs');
const { trainModel } = require('./numeric_core.cjs');
const [name, seed, noise, shortRate, epochs] = process.argv.slice(2);

function read(key, n) {
  const b = fs.readFileSync(key + '.bin');
  if (b.length !== 193*n*4) throw Error('Unexpected array length');
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset+b.length));
}
const {history,layers}=trainModel(read(noise,8000), read('val',1000), name,
                                 Number(epochs), Number(seed), Number(shortRate));
const snapshot={history, layers: layers.map(({name,I,O,w})=>({name,I,O,w}))};
fs.writeFileSync('result.json', JSON.stringify(snapshot));
