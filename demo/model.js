// Order quantity, safety stock and the stock simulation, as in the notebook.
export const Z = [[80, .842], [85, 1.036], [90, 1.282], [95, 1.645], [97, 1.881], [99, 2.326]];
export function plan({mean, std, lead, z, cost, hold, unit = 45}) {
  const year = mean * 52, h = unit * hold, eoq = Math.sqrt(2 * year * cost / h), safety = z * std * Math.sqrt(lead);
  return {eoq, safety, rop:mean * lead + safety, lead, total:year / eoq * cost + eoq / 2 * h};
}
export function simulate(demand, {eoq, rop, lead}) {
  let have = rop, due = 0, wait = 0; const stock = [], short = [];
  for (const d of demand) {
    if (wait === lead && due > 0) { have += due; due = 0; wait = 0; }
    short.push(Math.max(0, d - have)); have = Math.max(0, have - d);
    if (have <= rop && due === 0) { due = eoq; wait = 0; }
    if (due > 0) wait++;
    stock.push(have);
  }
  return {stock, short};
}
