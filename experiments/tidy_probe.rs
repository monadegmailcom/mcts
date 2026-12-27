// Network-free probe of counts of visible order on a cube ("tidiness"): the matching points (brick pairs
// whose shared sticker pairs all agree in colour) and three variants. Stand-alone, not part of the crate:
//   rustc -O experiments/tidy_probe.rs -o /tmp/tidy_probe
// Modes (env N = cube size, default 3; LIMIT, THREADS; `all18` = all layers on the 3x3x3):
//   facts | depth | climb <plies> <cubes> | beam <width> <cubes> <scramble> [all18] [pairs|planes|islands|stickers]
//   N=2 truth             the complete 2x2x2 with exact distances: peaks, tidy-up games by look-ahead
//   battery all18         last-defect cubes of the 3x3x3: exact distance, peak, nearest better-scored cube
//   stall <width> <cubes> all18   the same for the tidiest cubes of beams that did not solve
// Results: docs/playbooks/cube-ladder-plan.md, section 15.
use std::collections::{HashMap, HashSet};

type Pos = [i32; 3];
struct Model {
    stickers: usize,
    solved: Vec<u8>,
    cubie: Vec<Pos>,
    src: Vec<Vec<u16>>,          // per move: new[j] = old[src[j]]
    face_move: Vec<bool>,        // an outer layer
    pairs: Vec<Vec<(u16, u16)>>, // per brick pair: its sticker pairs
    axis: Vec<usize>,            // per move
    layer: Vec<usize>,           // per move: index of the layer on its axis
    pair_plane: Vec<u8>,         // per brick pair: the cut between two layers it lies across
    pair_bricks: Vec<(u8, u8)>,
    bricks: usize,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Metric {
    Pairs,
    Planes,
    Islands,
    Stickers,
}
const METRICS: [Metric; 4] = [Metric::Pairs, Metric::Planes, Metric::Islands, Metric::Stickers];
fn rot(a: usize, dir: i32, p: Pos) -> Pos {
    let (b, c) = ((a + 1) % 3, (a + 2) % 3);
    let mut q = p;
    q[b] = -p[c] * dir;
    q[c] = p[b] * dir;
    q
}
fn model(n: i32) -> Model {
    let coords: Vec<i32> = (0..n).map(|i| 2 * i - (n - 1)).collect();
    let mut list: Vec<(Pos, Pos)> = vec![]; // (cubie position, normal)
    let mut solved = vec![];
    for a in 0..3 {
        for s in [-1, 1] {
            for &u in &coords {
                for &v in &coords {
                    let mut p = [0; 3];
                    p[a] = s * (n - 1);
                    p[(a + 1) % 3] = u;
                    p[(a + 2) % 3] = v;
                    let mut nrm = [0; 3];
                    nrm[a] = s;
                    list.push((p, nrm));
                    solved.push((2 * a + (s + 1) as usize / 2) as u8);
                }
            }
        }
    }
    let index: HashMap<(Pos, Pos), usize> = list.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let (mut src, mut face_move, mut axis, mut layer) = (vec![], vec![], vec![], vec![]);
    for a in 0..3 {
        for (li, &l) in coords.iter().enumerate() {
            for dir in [1, -1] {
                let mut s: Vec<u16> = (0..list.len() as u16).collect();
                for (i, &(p, nrm)) in list.iter().enumerate() {
                    if p[a] == l {
                        s[index[&(rot(a, dir, p), rot(a, dir, nrm))]] = i as u16;
                    }
                }
                src.push(s);
                face_move.push(l.abs() == n - 1);
                axis.push(a);
                layer.push(li);
            }
        }
    }
    let mut groups: HashMap<(Pos, Pos), Vec<(u16, u16)>> = HashMap::new();
    for (i, &(p, nrm)) in list.iter().enumerate() {
        for b in 0..3 {
            if nrm[b] != 0 {
                continue;
            }
            let mut q = p;
            q[b] += 2;
            if let Some(&j) = index.get(&(q, nrm)) {
                groups.entry((p, q)).or_default().push((i as u16, j as u16));
            }
        }
    }
    let mut keys: Vec<_> = groups.keys().copied().collect();
    keys.sort();
    let pairs = keys.iter().map(|k| groups[k].clone()).collect();
    let mut cubies: Vec<Pos> = list.iter().map(|x| x.0).collect();
    cubies.sort();
    cubies.dedup();
    let brick = |p: &Pos| cubies.binary_search(p).unwrap() as u8;
    let pair_bricks = keys.iter().map(|(p, q)| (brick(p), brick(q))).collect();
    let pair_plane = keys
        .iter()
        .map(|(p, q)| {
            let b = (0..3).find(|&b| p[b] != q[b]).unwrap();
            (b as i32 * (n - 1) + (p[b] + 1 + (n - 2)) / 2) as u8
        })
        .collect();
    Model {
        stickers: list.len(),
        solved,
        cubie: list.iter().map(|x| x.0).collect(),
        src,
        face_move,
        pairs,
        axis,
        layer,
        pair_plane,
        pair_bricks,
        bricks: cubies.len(),
    }
}
impl Model {
    fn apply(&self, m: usize, s: &[u8], out: &mut [u8]) {
        for (o, &i) in out.iter_mut().zip(&self.src[m]) {
            *o = s[i as usize];
        }
    }
    // Four ways to count visible order. Pairs: matching neighbour bricks. Planes: the same pairs, squared per
    // cut between two layers (disorder along one cut costs less than the same disorder spread out).
    // Islands: bricks joined by matching pairs form blocks; sum of squared block sizes. Stickers: same-colour
    // neighbour stickers on a face.
    fn score(&self, s: &[u8], m: Metric) -> i32 {
        let hit = |g: &Vec<(u16, u16)>| g.iter().all(|&(i, j)| s[i as usize] == s[j as usize]);
        match m {
            Metric::Pairs => self.pairs.iter().filter(|g| hit(g)).count() as i32,
            Metric::Stickers => {
                self.pairs.iter().flatten().filter(|&&(i, j)| s[i as usize] == s[j as usize]).count() as i32
            }
            Metric::Planes => {
                let mut c = [0i32; 64];
                for (g, &p) in self.pairs.iter().zip(&self.pair_plane) {
                    if hit(g) {
                        c[p as usize] += 1;
                    }
                }
                c.iter().map(|x| x * x).sum()
            }
            Metric::Islands => {
                let mut par = [0u8; 160];
                for (i, p) in par.iter_mut().enumerate().take(self.bricks) {
                    *p = i as u8;
                }
                fn root(par: &mut [u8; 160], mut x: u8) -> u8 {
                    while par[x as usize] != x {
                        par[x as usize] = par[par[x as usize] as usize];
                        x = par[x as usize];
                    }
                    x
                }
                for (g, &(a, b)) in self.pairs.iter().zip(&self.pair_bricks) {
                    if hit(g) {
                        let (ra, rb) = (root(&mut par, a), root(&mut par, b));
                        par[ra as usize] = rb;
                    }
                }
                let mut size = [0i32; 160];
                for i in 0..self.bricks {
                    size[root(&mut par, i as u8) as usize] += 1;
                }
                size.iter().map(|x| x * x).sum()
            }
        }
    }
    fn run(&self, from: &[u8], seq: &[usize]) -> Vec<u8> {
        let (mut a, mut b) = (from.to_vec(), from.to_vec());
        for &m in seq {
            self.apply(m, &a, &mut b);
            std::mem::swap(&mut a, &mut b);
        }
        a
    }
    fn tidy(&self, s: &[u8]) -> u32 {
        self.pairs.iter().filter(|g| g.iter().all(|&(i, j)| s[i as usize] == s[j as usize])).count() as u32
    }
}
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 11) as usize % n
    }
}
fn hash(s: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in s {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        h ^= h >> 29;
    }
    h
}
fn scramble(md: &Model, moves: &[usize], d: usize, rng: &mut Rng) -> Vec<u8> {
    let (mut s, mut t, mut last) = (md.solved.clone(), md.solved.clone(), usize::MAX);
    for _ in 0..d {
        let m = loop {
            let m = moves[rng.below(moves.len())];
            if m != last ^ 1 {
                break m;
            }
        };
        md.apply(m, &s, &mut t);
        std::mem::swap(&mut s, &mut t);
        last = m;
    }
    s
}
// Best tidiness reachable within `left` more moves: (tidiness, moves used, first-to-last path).
fn look(
    md: &Model,
    moves: &[usize],
    s: &[u8],
    left: usize,
    last: usize,
    path: &mut Vec<usize>,
    best: &mut (u32, usize, Vec<usize>),
) {
    let t = md.tidy(s);
    if t > best.0 || (t == best.0 && path.len() < best.1) {
        *best = (t, path.len(), path.clone());
    }
    if left == 0 {
        return;
    }
    let mut out = vec![0u8; s.len()];
    for &m in moves {
        if m == last ^ 1 {
            continue;
        }
        md.apply(m, s, &mut out);
        path.push(m);
        look(md, moves, &out, left - 1, m, path, best);
        path.pop();
    }
}
fn climb(md: &Model, moves: &[usize], start: &[u8], plies: usize) -> (u32, usize) {
    let (mut s, mut used) = (start.to_vec(), 0);
    loop {
        let now = md.tidy(&s);
        let mut best = (now, 0, vec![]);
        look(md, moves, &s, plies, usize::MAX, &mut vec![], &mut best);
        if best.0 <= now {
            return (now, used);
        }
        for &m in &best.2 {
            let mut t = s.clone();
            md.apply(m, &s, &mut t);
            s = t;
        }
        used += best.2.len();
    }
}
// Beam ranked by raw tidiness; returns (best tidiness seen, Some(moves) if solved).
fn beam(
    md: &Model,
    mt: Metric,
    moves: &[usize],
    start: &[u8],
    width: usize,
    limit: usize,
    rng: &mut Rng,
) -> (u32, Option<usize>, u64, Vec<u8>) {
    let full = md.pairs.len() as u32;
    let mut held = start.to_vec();
    let mut seen: HashSet<u64> = HashSet::from([hash(start)]);
    let mut front: Vec<(Vec<u8>, Vec<u8>)> = vec![(start.to_vec(), vec![])];
    let mut best = md.tidy(start);
    let mut evals = 0u64;
    if best == full {
        return (best, Some(0), 0, held);
    }
    for step in 1..=limit {
        let mut next: Vec<(i32, u64, Vec<u8>, Vec<u8>)> = vec![];
        for (s, path) in &front {
            let last = path.last().map_or(usize::MAX, |&m| m as usize);
            for &m in moves {
                if m == last ^ 1 {
                    continue;
                }
                let mut out = vec![0u8; s.len()];
                md.apply(m, s, &mut out);
                if !seen.insert(hash(&out)) {
                    continue;
                }
                let t = md.score(&out, mt);
                evals += 1;
                if md.tidy(&out) == full {
                    // Replay the whole path from the start: the faces must come out uniform.
                    let (mut a, mut b) = (start.to_vec(), start.to_vec());
                    for &pm in path.iter().chain([&(m as u8)]) {
                        md.apply(pm as usize, &a, &mut b);
                        std::mem::swap(&mut a, &mut b);
                    }
                    let per = a.len() / 6;
                    assert!(a.chunks(per).all(|f| f.iter().all(|&c| c == f[0])), "replay is not solved");
                    assert_eq!(path.len() + 1, step);
                    return (full, Some(step), evals, out);
                }
                let mut p = path.clone();
                p.push(m as u8);
                next.push((t, rng.next(), out, p));
            }
        }
        if next.is_empty() {
            break;
        }
        next.sort_unstable_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)));
        next.truncate(width);
        let top = next.iter().take(64).map(|c| (md.tidy(&c.2), &c.2)).max_by_key(|c| c.0).unwrap();
        if top.0 > best {
            best = top.0;
            held = top.1.clone();
        }
        front = next.into_iter().map(|(_, _, s, p)| (s, p)).collect();
    }
    (best, None, evals, held)
}

// The whole 2x2x2 (one corner held still, 6 turns) with exact distances, against which a metric is judged.
struct Space {
    dist: Vec<u8>,
    nb: Vec<[u32; 6]>,
    states: Vec<u8>,
    per: usize,
}
fn space(md: &Model, moves: &[usize]) -> Space {
    let key = |s: &[u8]| s.iter().fold(0u128, |k, &c| k << 3 | c as u128);
    let per = md.stickers;
    let mut id: HashMap<u128, u32> = HashMap::from([(key(&md.solved), 0)]);
    let (mut states, mut dist, mut nb) = (md.solved.clone(), vec![0u8], vec![]);
    let mut out = vec![0u8; per];
    let mut i = 0;
    while i < dist.len() {
        let cur = states[i * per..(i + 1) * per].to_vec();
        let mut row = [0u32; 6];
        for (k, &m) in moves.iter().enumerate() {
            md.apply(m, &cur, &mut out);
            let next = dist.len() as u32;
            row[k] = *id.entry(key(&out)).or_insert_with(|| {
                states.extend_from_slice(&out);
                dist.push(dist[i] + 1);
                next
            });
        }
        nb.push(row);
        i += 1;
    }
    Space { dist, nb, states, per }
}
fn truth(md: &Model, moves: &[usize], threads: usize) {
    let sp = space(md, moves);
    let n = sp.dist.len();
    let far = *sp.dist.iter().max().unwrap() as usize;
    let mut by = vec![0usize; far + 1];
    for &d in &sp.dist {
        by[d as usize] += 1;
    }
    println!("2x2x2 with {} turns: {n} cubes, farthest {far} turns; cubes by distance {by:?}", moves.len());
    let closer: f64 = (1..n)
        .map(|i| sp.nb[i].iter().filter(|&&j| sp.dist[j as usize] < sp.dist[i]).count() as f64 / 6.0)
        .sum::<f64>()
        / (n - 1) as f64;
    println!("a turn picked at random brings the cube closer in {:.1}% of cases", 100.0 * closer);
    for mt in METRICS {
        let sc: Vec<i32> = (0..n).map(|i| md.score(&sp.states[i * sp.per..(i + 1) * sp.per], mt)).collect();
        let full = sc[0] as f64;
        // mean score by distance, correlation
        let mut sum = vec![0f64; far + 1];
        for i in 0..n {
            sum[sp.dist[i] as usize] += sc[i] as f64;
        }
        let means: Vec<String> = (0..=far).map(|d| format!("{:.0}", 100.0 * sum[d] / by[d] as f64 / full)).collect();
        let (mx, my) = (
            sc.iter().map(|&x| x as f64).sum::<f64>() / n as f64,
            sp.dist.iter().map(|&x| x as f64).sum::<f64>() / n as f64,
        );
        let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let (x, y) = (sc[i] as f64 - mx, sp.dist[i] as f64 - my);
            sxy += x * y;
            sxx += x * x;
            syy += y * y;
        }
        // peaks and the best-scored neighbour
        let (mut peaks, mut strict, mut guide) = (vec![], 0usize, 0f64);
        for i in 1..n {
            let top = sp.nb[i].iter().map(|&j| sc[j as usize]).max().unwrap();
            if top <= sc[i] {
                peaks.push(i as u32);
            }
            if top < sc[i] {
                strict += 1;
            }
            let best: Vec<u32> = sp.nb[i].iter().copied().filter(|&j| sc[j as usize] == top).collect();
            guide += best.iter().filter(|&&j| sp.dist[j as usize] < sp.dist[i]).count() as f64 / best.len() as f64;
        }
        // escape: turns from a peak to the nearest cube that scores strictly higher
        let sample: Vec<u32> = peaks.iter().copied().step_by((peaks.len() / 4000).max(1)).collect();
        let esc: Vec<(u8, u8)> = std::thread::scope(|scope| {
            let hs: Vec<_> = sample
                .chunks(sample.len().div_ceil(threads).max(1))
                .map(|c| {
                    let (sp, sc) = (&sp, &sc);
                    scope.spawn(move || {
                        let mut seen = vec![0u32; sp.dist.len()];
                        c.iter()
                            .enumerate()
                            .map(|(stamp, &p)| {
                                let stamp = stamp as u32 + 1;
                                let (mut front, mut depth) = (vec![p], 0u8);
                                seen[p as usize] = stamp;
                                loop {
                                    depth += 1;
                                    let mut next = vec![];
                                    for &i in &front {
                                        for &j in &sp.nb[i as usize] {
                                            if seen[j as usize] != stamp {
                                                seen[j as usize] = stamp;
                                                next.push(j);
                                            }
                                        }
                                    }
                                    if next.iter().any(|&j| sc[j as usize] > sc[p as usize]) {
                                        return (depth, sp.dist[p as usize]);
                                    }
                                    front = next;
                                }
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        let mut hist = vec![0usize; 16];
        for e in &esc {
            hist[e.0 as usize] += 1;
        }
        let trap = esc.iter().filter(|e| e.0 >= 4).count() as f64 / esc.len().max(1) as f64;
        println!("\n{mt:?} (solved = {full}): mean score in % by distance 0..{far}: {}", means.join(" "));
        println!(
            "  correlation with distance {:.3}; best-scored turn brings closer in {:.1}%",
            sxy / (sxx * syy).sqrt(),
            100.0 * guide / (n - 1) as f64
        );
        println!(
            "  cubes with no better neighbour: {} ({:.1}%), of which every neighbour is worse: {strict} ({:.1}%)",
            peaks.len(),
            100.0 * peaks.len() as f64 / n as f64,
            100.0 * strict as f64 / n as f64
        );
        println!(
            "  turns to the nearest better cube, sample of {}: {:?}; 4 or more: {:.1}%; \
             mean distance to solved of the sample {:.1}",
            esc.len(),
            &hist[1..12],
            100.0 * trap,
            esc.iter().map(|e| e.1 as f64).sum::<f64>() / esc.len().max(1) as f64
        );
        // A tidy-up game: look `h` turns ahead for the cube worth most (score/full, each turn a factor gamma),
        // take one turn towards it, repeat; it rests where nothing within reach is worth more.
        let plain: Vec<f32> = sc.iter().map(|&x| x as f32 / full as f32).collect();
        // capped: an unsolved cube is never worth more than the farthest cube's way to solved
        for (gamma, capped) in [(0.9f32, false), (0.95, false), (0.9, true), (0.95, true)] {
            let cap = if capped { gamma.powi(far as i32) } else { 1.0 };
            let phi: Vec<f32> = (0..n).map(|i| if i == 0 { 1.0 } else { cap * plain[i] }).collect();
            let mut prev = phi.clone();
            let mut line = vec![];
            for h in 1..=far {
                let cur: Vec<f32> = (0..n)
                    .map(|i| phi[i].max(gamma * sp.nb[i].iter().map(|&j| prev[j as usize]).fold(0.0, f32::max)))
                    .collect();
                let mut fate = vec![0u8; n]; // 1 ends solved, 2 rests unsolved
                let mut solved = 0usize;
                let mut rest_at = 0f64;
                for i in 0..n {
                    let (mut chain, mut at) = (vec![], i);
                    while fate[at] == 0 {
                        if cur[at] <= phi[at] {
                            fate[at] = if at == 0 { 1 } else { 2 };
                            break;
                        }
                        chain.push(at);
                        at = *sp.nb[at].iter().max_by(|&&a, &&b| prev[a as usize].total_cmp(&prev[b as usize])).unwrap()
                            as usize;
                    }
                    for c in chain {
                        fate[c] = fate[at];
                    }
                    solved += (fate[i] == 1) as usize;
                }
                for i in 0..n {
                    if cur[i] <= phi[i] && i != 0 {
                        rest_at += 1.0;
                    }
                }
                line.push(format!("{h}:{:.1}%({:.0}k)", 100.0 * solved as f64 / n as f64, rest_at / 1000.0));
                prev = cur;
            }
            println!(
                "  games ending solved by look-ahead (resting places), factor {gamma}{}: {}",
                if capped { " capped" } else { "" },
                line.join(" ")
            );
        }
        // The same metric as a potential on top of the distance reward (potential 0 at solved).
        let (gamma, pot) = (0.9f64, |i: usize| sc[i] as f64 / full - 1.0);
        let mut v = vec![0f64; n];
        let q = |v: &Vec<f64>, i: usize, j: usize| {
            if j == 0 {
                1.0 - pot(i)
            } else {
                gamma * pot(j) - pot(i) + gamma * v[j]
            }
        };
        for _ in 0..far + 2 {
            v =
                (0..n)
                    .map(|i| {
                        if i == 0 {
                            0.0
                        } else {
                            sp.nb[i].iter().map(|&j| q(&v, i, j as usize)).fold(f64::MIN, f64::max)
                        }
                    })
                    .collect();
        }
        let wrong = (1..n)
            .filter(|&i| {
                let best =
                    *sp.nb[i].iter().max_by(|&&a, &&b| q(&v, i, a as usize).total_cmp(&q(&v, i, b as usize))).unwrap();
                sp.dist[best as usize] >= sp.dist[i]
            })
            .count();
        println!("  as a bonus on top of the distance reward: cubes whose best turn does not bring closer: {wrong}");
    }
}

// The solved cube as it lies after turning the whole cube: 24 colourings.
fn orientations(md: &Model) -> Vec<Vec<u8>> {
    let mut all = vec![md.solved.clone()];
    let mut i = 0;
    while i < all.len() {
        for a in 0..3 {
            let whole: Vec<usize> = (0..md.src.len()).filter(|&m| md.axis[m] == a && m % 2 == 0).collect();
            let turned = md.run(&all[i], &whole);
            if !all.contains(&turned) {
                all.push(turned);
            }
        }
        i += 1;
    }
    all
}
// Every cube within `depth` turns of solved (in any orientation), by fingerprint, with its distance.
fn near_solved(md: &Model, moves: &[usize], depth: u8) -> HashMap<u64, u8> {
    let mut front = orientations(md);
    let mut near: HashMap<u64, u8> = front.iter().map(|s| (hash(s), 0)).collect();
    let mut out = vec![0u8; md.stickers];
    for d in 1..=depth {
        let mut next = vec![];
        for s in &front {
            for &m in moves {
                md.apply(m, s, &mut out);
                if let std::collections::hash_map::Entry::Vacant(e) = near.entry(hash(&out)) {
                    e.insert(d);
                    if d < depth {
                        next.push(out.clone());
                    }
                }
            }
        }
        front = next;
    }
    near
}
#[derive(Clone, Copy)]
struct Found {
    dist: u8,
    esc: [u8; 4],
}
// All cubes within `max` turns of `s`: the nearest one known to be near solved, and per metric the nearest
// one that scores higher than `own` (looked for up to `score_to` turns).
fn around(
    md: &Model,
    moves: &[usize],
    s: &[u8],
    k: usize,
    max: usize,
    score_to: usize,
    last: [usize; 2],
    near: &HashMap<u64, u8>,
    own: &[i32; 4],
    f: &mut Found,
) {
    if let Some(&d) = near.get(&hash(s)) {
        f.dist = f.dist.min(k as u8 + d);
    }
    if k > 0 && k <= score_to {
        for (i, mt) in METRICS.iter().copied().enumerate() {
            if f.esc[i] as usize > k && md.score(s, mt) > own[i] {
                f.esc[i] = k as u8;
            }
        }
    }
    if k == max {
        return;
    }
    let mut out = vec![0u8; s.len()];
    for &m in moves {
        let l = last[0];
        if l != usize::MAX
            && (m == l ^ 1 || (md.axis[m] == md.axis[l] && md.layer[m] < md.layer[l]) || (m == l && l == last[1]))
        {
            continue;
        }
        md.apply(m, s, &mut out);
        around(md, moves, &out, k + 1, max, score_to, [m, l], near, own, f);
    }
}
fn examine(
    md: &Model,
    moves: &[usize],
    s: &[u8],
    max: usize,
    score_to: usize,
    near: &HashMap<u64, u8>,
    threads: usize,
) -> (Found, [i32; 4], [bool; 4]) {
    let own: [i32; 4] = std::array::from_fn(|i| md.score(s, METRICS[i]));
    let mut out = vec![0u8; s.len()];
    let peak: [bool; 4] = std::array::from_fn(|i| {
        moves.iter().all(|&m| {
            md.apply(m, s, &mut out);
            md.score(&out, METRICS[i]) < own[i]
        })
    });
    let mut first = Found { dist: u8::MAX, esc: [u8::MAX; 4] };
    around(md, moves, s, 0, 0, 0, [usize::MAX; 2], near, &own, &mut first);
    let parts: Vec<Found> = std::thread::scope(|sc| {
        let hs: Vec<_> = moves
            .chunks(moves.len().div_ceil(threads))
            .map(|c| {
                let own = &own;
                sc.spawn(move || {
                    let (mut f, mut out) = (first, vec![0u8; s.len()]);
                    for &m in c {
                        md.apply(m, s, &mut out);
                        around(md, moves, &out, 1, max, score_to, [m, usize::MAX], near, own, &mut f);
                    }
                    f
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let f = parts
        .into_iter()
        .fold(first, |a, b| Found { dist: a.dist.min(b.dist), esc: std::array::from_fn(|i| a.esc[i].min(b.esc[i])) });
    (f, own, peak)
}
fn report(md: &Model, name: &str, r: &(Found, [i32; 4], [bool; 4]), bound: usize, score_to: usize) {
    let full: [i32; 4] = std::array::from_fn(|i| md.score(&md.solved, METRICS[i]));
    let dist = if r.0.dist == u8::MAX { format!("more than {bound}") } else { format!("{}", r.0.dist) };
    let per: Vec<String> = (0..4)
        .map(|i| {
            format!(
                "{:?} {}/{} {} better in {}",
                METRICS[i],
                r.1[i],
                full[i],
                if r.2[i] { "peak" } else { "-" },
                if r.0.esc[i] == u8::MAX { format!(">{score_to}") } else { format!("{}", r.0.esc[i]) }
            )
        })
        .collect();
    println!("{name:34} turns to solved: {dist:13} | {}", per.join(" | "));
}
fn metric_arg(args: &[String]) -> Metric {
    METRICS
        .iter()
        .copied()
        .find(|m| args.iter().any(|a| a.eq_ignore_ascii_case(&format!("{m:?}"))))
        .unwrap_or(Metric::Pairs)
}
fn stats(v: &[f64]) -> (f64, f64, f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt();
    (mean, sd, v.iter().cloned().fold(f64::MAX, f64::min), v.iter().cloned().fold(f64::MIN, f64::max))
}
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let what = args.get(1).map(String::as_str).unwrap_or("facts");
    for n in [2, 3, 4, 5] {
        let md = model(n);
        let mut kinds: HashMap<usize, usize> = HashMap::new();
        for g in &md.pairs {
            *kinds.entry(g.len()).or_default() += 1;
        }
        if what == "facts" {
            println!(
                "n={n}: stickers {} moves {} brick pairs {} (by shared sticker pairs: {:?}) solved tidy {}",
                md.stickers,
                md.src.len(),
                md.pairs.len(),
                kinds,
                md.tidy(&md.solved)
            );
        }
    }
    let size: i32 = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let limit: usize = std::env::var("LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
    let threads: usize = std::env::var("THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
    let md = model(size);
    let all: Vec<usize> = (0..md.src.len()).collect();
    let face: Vec<usize> = all.iter().copied().filter(|&m| md.face_move[m]).collect();
    let moves = if size != 3 || args.iter().any(|a| a == "all18") { &all } else { &face };
    let mut rng = Rng(0x9e3779b97f4a7c15);
    match what {
        "facts" => {
            let mut out = md.solved.clone();
            md.apply(face[0], &md.solved, &mut out);
            println!("one face turn from solved: {}", md.tidy(&out));
            md.apply(all[2], &md.solved, &mut out);
            println!("one middle turn from solved: {}", md.tidy(&out));
            let mut by_cubie: HashMap<Pos, Vec<usize>> = HashMap::new();
            for (i, &p) in md.cubie.iter().enumerate() {
                by_cubie.entry(p).or_default().push(i);
            }
            let mut flip = md.solved.clone();
            for st in by_cubie.values().filter(|v| v.len() == 2) {
                flip.swap(st[0], st[1]);
            }
            println!("superflip (every edge flipped in place): {}", md.tidy(&flip));
            let mut one = md.solved.clone();
            let st = by_cubie.values().find(|v| v.len() == 2).unwrap();
            one.swap(st[0], st[1]);
            println!("one edge flipped (not reachable alone): {}", md.tidy(&one));
            let mut tw = md.solved.clone();
            for (p, fwd) in [([2, 2, 2], true), ([-2, -2, -2], false)] {
                let st = &by_cubie[&p];
                let c: Vec<u8> = st.iter().map(|&i| md.solved[i]).collect();
                for k in 0..3 {
                    tw[st[k]] = c[(k + if fwd { 1 } else { 2 }) % 3];
                }
            }
            println!("two opposite corners twisted in place: {}", md.tidy(&tw));
            let rnd: Vec<f64> = (0..20000).map(|_| md.tidy(&scramble(&md, moves, 100, &mut rng)) as f64).collect();
            let mut hist = [0usize; 49];
            for &x in &rnd {
                hist[x as usize] += 1;
            }
            println!("random cubes: {:?}; histogram 0..: {:?}", stats(&rnd), &hist[..16]);
        }
        "depth" => {
            for d in (1..=16).chain([18, 20, 25, 30, 100]) {
                let v: Vec<f64> = (0..5000).map(|_| md.tidy(&scramble(&md, moves, d, &mut rng)) as f64).collect();
                let (m, sd, lo, hi) = stats(&v);
                println!("depth {d:3}: mean {m:5.2} sd {sd:4.2} min {lo} max {hi}");
            }
        }
        "climb" => {
            let plies: usize = args[2].parse().unwrap();
            let cubes: usize = args[3].parse().unwrap();
            let starts: Vec<Vec<u8>> = (0..cubes).map(|_| scramble(&md, moves, 100, &mut rng)).collect();
            let res: Vec<(u32, usize)> = std::thread::scope(|sc| {
                let hs: Vec<_> = starts
                    .chunks(cubes.div_ceil(10))
                    .map(|c| {
                        let md = &md;
                        sc.spawn(move || c.iter().map(|s| climb(md, moves, s, plies)).collect::<Vec<_>>())
                    })
                    .collect();
                hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
            });
            let t: Vec<f64> = res.iter().map(|r| r.0 as f64).collect();
            let u: Vec<f64> = res.iter().map(|r| r.1 as f64).collect();
            let start: Vec<f64> = starts.iter().map(|s| md.tidy(s) as f64).collect();
            println!(
                "look-ahead {plies}: start {:.1}, stalls at {:?} of 48 after {:.0} moves; solved {} of {cubes}",
                stats(&start).0,
                stats(&t),
                stats(&u).0,
                res.iter().filter(|r| r.0 == 48).count()
            );
        }
        "beam" => {
            let width: usize = args[2].parse().unwrap();
            let cubes: usize = args[3].parse().unwrap();
            let depth: usize = args[4].parse().unwrap();
            let starts: Vec<(Vec<u8>, u64)> =
                (0..cubes).map(|_| (scramble(&md, moves, depth, &mut rng), rng.next())).collect();
            let mt = metric_arg(&args);
            let res: Vec<(u32, Option<usize>, u64, Vec<u8>)> = std::thread::scope(|sc| {
                let hs: Vec<_> = starts
                    .chunks(cubes.div_ceil(threads))
                    .map(|c| {
                        let md = &md;
                        sc.spawn(move || {
                            c.iter()
                                .map(|(s, seed)| beam(md, mt, moves, s, width, limit, &mut Rng(*seed | 1)))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
            });
            let solved: Vec<f64> = res.iter().filter_map(|r| r.1.map(|m| m as f64)).collect();
            let best: Vec<f64> = res.iter().filter(|r| r.1.is_none()).map(|r| r.0 as f64).collect();
            let ev = res.iter().map(|r| r.2 as f64).sum::<f64>() / cubes as f64;
            println!(
                "{mt:?} n={size} moves {} limit {limit} beam width {width}, scramble {depth}: solved {} of {cubes} \
                 (moves {:.1}), {:.0}k cubes scored each; unsolved peak of {} at {:?}",
                moves.len(),
                solved.len(),
                if solved.is_empty() { 0.0 } else { stats(&solved).0 },
                ev / 1000.0,
                md.pairs.len(),
                if best.is_empty() { (0.0, 0.0, 0.0, 0.0) } else { stats(&best) }
            );
        }
        "truth" => {
            assert_eq!(size, 2);
            let six: Vec<usize> = all.iter().copied().filter(|&m| md.layer[m] == 1).collect();
            truth(&md, &six, threads);
        }
        "battery" | "stall" => {
            assert_eq!(size, 3);
            let near_depth: u8 = std::env::var("NEAR").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
            let max: usize = std::env::var("AROUND").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
            let score_to: usize = std::env::var("SCORE_TO").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
            let near = near_solved(&md, &all, near_depth);
            println!(
                "{} cubes within {near_depth} turns of solved; looking {max} turns around each cube, \
                 scores up to {score_to}",
                near.len()
            );
            let mv = |a: usize, l: usize, back: bool| a * 6 + l * 2 + back as usize;
            let (r, u, d, mid) = (mv(0, 2, false), mv(1, 2, false), mv(1, 0, false), mv(0, 1, false));
            let inv = |q: &[usize]| q.iter().rev().map(|m| m ^ 1).collect::<Vec<_>>();
            let twist = [r, u, r ^ 1, u ^ 1].repeat(2);
            let mut by_cubie: HashMap<Pos, Vec<usize>> = HashMap::new();
            for (i, &p) in md.cubie.iter().enumerate() {
                by_cubie.entry(p).or_default().push(i);
            }
            let solved = orientations(&md);
            assert_eq!(solved.len(), 24);
            // Bricks that differ from the solved cube, by their number of stickers, in the best orientation.
            let changed = |s: &[u8]| {
                solved
                    .iter()
                    .map(|t| {
                        let mut c: Vec<usize> = by_cubie
                            .values()
                            .filter(|st| st.iter().any(|&i| s[i] != t[i]))
                            .map(|st| st.len())
                            .collect();
                        c.sort();
                        c
                    })
                    .min_by_key(|c| c.len())
                    .unwrap()
            };
            let mut cubes: Vec<(String, Vec<u8>)> = vec![];
            if what == "battery" {
                let seqs: Vec<(&str, Vec<usize>)> = vec![
                    ("one face turn", vec![r]),
                    ("one middle turn", vec![mid]),
                    ("two face turns", vec![r, u]),
                    ("three face turns", vec![r, u, mv(2, 2, false)]),
                    ("3 edges cycled", vec![mid ^ 1, u, u, mid, u, u]),
                    ("3 corners cycled", vec![r, u, r ^ 1, d, r, u ^ 1, r ^ 1, d ^ 1]),
                    ("2 neighbour corners twisted", [twist.clone(), vec![d], inv(&twist), vec![d ^ 1]].concat()),
                    ("2 corners across a face twisted", [twist.clone(), vec![d, d], inv(&twist), vec![d, d]].concat()),
                ];
                for (name, q) in seqs {
                    cubes.push((format!("{name} ({} turns made)", q.len()), md.run(&md.solved, &q)));
                }
                let mut flip = md.solved.clone();
                for p in [[0, 2, 2], [2, 2, 0]] {
                    let st = &by_cubie[&p];
                    flip.swap(st[0], st[1]);
                }
                cubes.push(("2 edges flipped".into(), flip));
            } else {
                let width: usize = args[2].parse().unwrap();
                let n: usize = args[3].parse().unwrap();
                let starts: Vec<(Vec<u8>, u64)> =
                    (0..n).map(|_| (scramble(&md, moves, 100, &mut rng), rng.next())).collect();
                let res: Vec<(u32, Option<usize>, u64, Vec<u8>)> = std::thread::scope(|sc| {
                    let hs: Vec<_> = starts
                        .chunks(n.div_ceil(threads))
                        .map(|c| {
                            let md = &md;
                            sc.spawn(move || {
                                c.iter()
                                    .map(|(s, seed)| {
                                        beam(md, Metric::Pairs, moves, s, width, limit, &mut Rng(*seed | 1))
                                    })
                                    .collect::<Vec<_>>()
                            })
                        })
                        .collect();
                    hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
                });
                for (i, r) in res.iter().enumerate().filter(|r| r.1 .1.is_none()) {
                    cubes.push((format!("cube {i}: beam's tidiest"), r.3.clone()));
                }
                println!("width {width}: {} of {n} unsolved", cubes.len());
            }
            for (name, s) in &cubes {
                let r = examine(&md, &all, s, max, score_to, &near, threads);
                report(
                    &md,
                    &format!("{name} bricks changed {:?}", changed(s)),
                    &r,
                    near_depth as usize + max,
                    score_to,
                );
            }
        }
        _ => {}
    }
}
