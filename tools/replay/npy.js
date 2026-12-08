// Minimal reader for little-endian float32 C-order .npy files (version 1.0 to 3.0).
export function readNpy(buffer) {
  const magic = buffer.subarray(0, 6).toString('latin1');
  if (magic !== '\x93NUMPY') throw new Error('not an .npy file');
  const major = buffer[6];
  const headerLength = major === 1 ? buffer.readUInt16LE(8) : buffer.readUInt32LE(8);
  const start = major === 1 ? 10 : 12;
  const header = buffer.subarray(start, start + headerLength).toString('latin1');
  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  const fortran = /'fortran_order':\s*(True|False)/.exec(header)?.[1];
  const shape = /'shape':\s*\(([^)]*)\)/.exec(header)?.[1]
    .split(',').map((s) => s.trim()).filter(Boolean).map(Number);
  if (descr !== '<f4' || fortran !== 'False') {
    throw new Error(`unsupported .npy (descr ${descr}, fortran_order ${fortran})`);
  }
  const offset = start + headerLength;
  const count = shape.reduce((a, b) => a * b, 1);
  const data = new Float32Array(count);
  for (let i = 0; i < count; i++) data[i] = buffer.readFloatLE(offset + 4 * i);
  return { shape, data };
}
