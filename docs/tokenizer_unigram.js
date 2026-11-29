/**
 * Pure-JS SentencePiece Unigram Viterbi Tokenizer compatible with HuggingFace `tokenizer.json`.
 * Mirrors `WhitespaceSplit` -> `Metaspace("▁")` -> Viterbi Unigram DP -> `<s> ... </s>`.
 */
export class UnigramTokenizer {
  constructor(tokenizerJson) {
    const vocab = tokenizerJson.model.vocab;
    this.unkId = tokenizerJson.model.unk_id ?? 3;
    this.bosId = 0; // <s>
    this.padId = 1; // <pad>
    this.eosId = 2; // </s>
    this.pieceToInfo = new Map();
    this.maxPieceLen = 0;

    for (let id = 0; id < vocab.length; id++) {
      const [piece, score] = vocab[id];
      this.pieceToInfo.set(piece, { id, score });
      if (piece.length > this.maxPieceLen) {
        this.maxPieceLen = piece.length;
      }
    }
  }

  _encodeWord(word) {
    const s = "\u2581" + word;
    const n = s.length;
    const bestScore = new Float64Array(n + 1);
    const bestLen = new Int32Array(n + 1);
    const bestId = new Int32Array(n + 1);

    bestScore.fill(-Infinity);
    bestScore[0] = 0.0;

    for (let i = 0; i < n; i++) {
      if (bestScore[i] === -Infinity) continue;
      let matched = false;
      const maxEnd = Math.min(n, i + this.maxPieceLen);
      for (let end = i + 1; end <= maxEnd; end++) {
        const sub = s.slice(i, end);
        const info = this.pieceToInfo.get(sub);
        if (info !== undefined) {
          matched = true;
          const cand = bestScore[i] + info.score;
          if (cand > bestScore[end]) {
            bestScore[end] = cand;
            bestLen[end] = end - i;
            bestId[end] = info.id;
          }
        }
      }
      if (!matched) {
        // Fallback single code-unit as <unk> with heavy penalty
        const cand = bestScore[i] - 100.0;
        if (cand > bestScore[i + 1]) {
          bestScore[i + 1] = cand;
          bestLen[i + 1] = 1;
          bestId[i + 1] = this.unkId;
        }
      }
    }

    const ids = [];
    let pos = n;
    while (pos > 0) {
      ids.push(bestId[pos]);
      pos -= bestLen[pos] || 1;
    }
    ids.reverse();

    // Collapse consecutive <unk> tokens like SentencePiece
    const collapsed = [];
    for (const id of ids) {
      if (id === this.unkId && collapsed.length > 0 && collapsed[collapsed.length - 1] === this.unkId) {
        continue;
      }
      collapsed.push(id);
    }
    return collapsed;
  }

  encode(text, maxLength = 64) {
    const normalized = String(text || "").normalize("NFKC").trim();
    const words = normalized ? normalized.split(/\s+/) : [];
    const ids = [this.bosId];
    for (const w of words) {
      const wIds = this._encodeWord(w);
      for (const id of wIds) {
        if (ids.length >= maxLength - 1) break;
        ids.push(id);
      }
      if (ids.length >= maxLength - 1) break;
    }
    ids.push(this.eosId);
    return ids;
  }
}
