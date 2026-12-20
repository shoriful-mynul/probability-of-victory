import { useEffect, useMemo, useRef, useState } from 'react';
import { Chess, Color, Move, PieceSymbol, Square } from 'chess.js';
import { ArrowLeftRight, RotateCcw, Undo2 } from 'lucide-react';
import { ChessPieceSvg } from './ChessPieceSvg';

const FILES = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'] as const;
const RANKS = ['8', '7', '6', '5', '4', '3', '2', '1'] as const;

const PIECE_NAME: Record<PieceSymbol, string> = {
  p: 'Pawn',
  n: 'Knight',
  b: 'Bishop',
  r: 'Rook',
  q: 'Queen',
  k: 'King',
};

const CAPTURE_SORT_ORDER: Record<PieceSymbol, number> = {
  q: 0,
  r: 1,
  b: 2,
  n: 3,
  p: 4,
  k: 5,
};

const PROMOTION_PIECES: PieceSymbol[] = ['q', 'r', 'b', 'n'];

interface PendingPromotion {
  from: Square;
  to: Square;
  color: Color;
}

export function InteractiveChessboard() {
  const gameRef = useRef<Chess>(new Chess());
  const historyScrollRef = useRef<HTMLDivElement>(null);

  const [fen, setFen] = useState<string>(() => gameRef.current.fen());
  const [orientation, setOrientation] = useState<'white' | 'black'>('white');
  const [selectedSquare, setSelectedSquare] = useState<Square | null>(null);
  const [dragSourceSquare, setDragSourceSquare] = useState<Square | null>(null);
  const [dragOverSquare, setDragOverSquare] = useState<Square | null>(null);
  const [pendingPromotion, setPendingPromotion] = useState<PendingPromotion | null>(null);
  const [illegalNotice, setIllegalNotice] = useState<string | null>(null);

  // Derive all board state strictly from the live chess.js instance on each fen update
  const snapshot = useMemo(() => {
    const game = gameRef.current;
    const board = game.board(); // 8x8 array from rank 8 -> rank 1, file a -> h
    const historyVerbose: Move[] = game.history({ verbose: true });
    const lastMove = historyVerbose.length > 0 ? historyVerbose[historyVerbose.length - 1] : null;
    const turn = game.turn();
    const inCheck = game.isCheck();
    const isCheckmate = game.isCheckmate();
    const isStalemate = game.isStalemate();
    const isThreefold = game.isThreefoldRepetition();
    const isInsufficient = game.isInsufficientMaterial();
    const isFiftyMoves = game.isDrawByFiftyMoves();
    const isDraw = game.isDraw();

    // Locate checked king square for subtle visual highlight
    let checkedKingSquare: Square | null = null;
    if (inCheck) {
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          const piece = board[r][c];
          if (piece && piece.type === 'k' && piece.color === turn) {
            checkedKingSquare = piece.square;
            break;
          }
        }
        if (checkedKingSquare) break;
      }
    }

    // Captured pieces derived strictly from move history (no material evaluation score)
    const capturedByWhite: PieceSymbol[] = [];
    const capturedByBlack: PieceSymbol[] = [];
    for (const move of historyVerbose) {
      if (move.captured) {
        if (move.color === 'w') {
          capturedByWhite.push(move.captured);
        } else {
          capturedByBlack.push(move.captured);
        }
      }
    }
    capturedByWhite.sort((a, b) => CAPTURE_SORT_ORDER[a] - CAPTURE_SORT_ORDER[b]);
    capturedByBlack.sort((a, b) => CAPTURE_SORT_ORDER[a] - CAPTURE_SORT_ORDER[b]);

    // Group move history into standard full-move pairs
    const movePairs: { num: number; white: Move; black?: Move }[] = [];
    for (let i = 0; i < historyVerbose.length; i += 2) {
      movePairs.push({
        num: Math.floor(i / 2) + 1,
        white: historyVerbose[i],
        black: historyVerbose[i + 1],
      });
    }

    return {
      board,
      historyVerbose,
      lastMove,
      turn,
      inCheck,
      isCheckmate,
      isStalemate,
      isThreefold,
      isInsufficient,
      isFiftyMoves,
      isDraw,
      isGameOver: game.isGameOver(),
      checkedKingSquare,
      capturedByWhite,
      capturedByBlack,
      movePairs,
    };
  }, [fen]);

  // Compute legal targets for the currently selected or dragged piece
  const activeSourceSquare = dragSourceSquare ?? selectedSquare;
  const legalMovesFromActive = useMemo(() => {
    if (!activeSourceSquare) return new Map<Square, Move[]>();
    const map = new Map<Square, Move[]>();
    const legal = gameRef.current.moves({ square: activeSourceSquare, verbose: true });
    for (const mv of legal) {
      const existing = map.get(mv.to) ?? [];
      existing.push(mv);
      map.set(mv.to, existing);
    }
    return map;
  }, [activeSourceSquare, fen]);

  // Keep move history container scrolled gently to the latest move without scrolling the page
  useEffect(() => {
    const el = historyScrollRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [snapshot.historyVerbose.length]);

  const executeMove = (from: Square, to: Square, promotion?: PieceSymbol): boolean => {
    const game = gameRef.current;
    try {
      const result = game.move(
        promotion ? { from, to, promotion } : { from, to }
      );
      if (!result) return false;
      setFen(game.fen());
      setSelectedSquare(null);
      setDragSourceSquare(null);
      setDragOverSquare(null);
      setPendingPromotion(null);
      setIllegalNotice(null);
      return true;
    } catch {
      return false;
    }
  };

  const attemptMoveOrPromote = (from: Square, to: Square, showIllegalMsg = true) => {
    const game = gameRef.current;
    if (game.isGameOver()) return;

    const candidates = game
      .moves({ square: from, verbose: true })
      .filter((mv) => mv.to === to);

    if (candidates.length === 0) {
      if (showIllegalMsg && from !== to) {
        setIllegalNotice('Illegal move rejected — only standard legal chess moves are permitted.');
      }
      setDragSourceSquare(null);
      setDragOverSquare(null);
      return;
    }

    const needsPromotion = candidates.some((mv) => Boolean(mv.promotion));
    if (needsPromotion) {
      setPendingPromotion({ from, to, color: game.turn() });
      setDragSourceSquare(null);
      setDragOverSquare(null);
      setIllegalNotice(null);
      return;
    }

    executeMove(from, to);
  };

  const handleSquareClick = (square: Square) => {
    if (pendingPromotion) return;
    const game = gameRef.current;
    const clickedPiece = game.get(square);

    // Clicking a friendly piece selects or switches selection
    if (clickedPiece && clickedPiece.color === game.turn()) {
      if (selectedSquare === square) {
        setSelectedSquare(null);
      } else {
        setSelectedSquare(square);
        setIllegalNotice(null);
      }
      return;
    }

    // If a piece is already selected, attempt the move
    if (selectedSquare) {
      const isLegalTarget = legalMovesFromActive.has(square);
      if (isLegalTarget) {
        attemptMoveOrPromote(selectedSquare, square, true);
      } else {
        setIllegalNotice('Illegal move rejected — only standard legal chess moves are permitted.');
        setSelectedSquare(null);
      }
    }
  };

  const handleDragStart = (e: React.DragEvent<HTMLButtonElement>, square: Square) => {
    const game = gameRef.current;
    const piece = game.get(square);
    if (!piece || piece.color !== game.turn() || game.isGameOver() || pendingPromotion) {
      e.preventDefault();
      return;
    }
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData('text/plain', square);
    setSelectedSquare(square);
    setDragSourceSquare(square);
    setIllegalNotice(null);
  };

  const handleDragOver = (e: React.DragEvent<HTMLButtonElement>, square: Square) => {
    if (!dragSourceSquare) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    if (dragOverSquare !== square) {
      setDragOverSquare(square);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLButtonElement>, targetSquare: Square) => {
    e.preventDefault();
    const from = (e.dataTransfer.getData('text/plain') as Square) || dragSourceSquare;
    if (!from) return;
    if (from === targetSquare) {
      setDragSourceSquare(null);
      setDragOverSquare(null);
      return;
    }
    attemptMoveOrPromote(from, targetSquare, true);
  };

  const handleDragEnd = () => {
    setDragSourceSquare(null);
    setDragOverSquare(null);
  };

  const handleUndo = () => {
    const game = gameRef.current;
    if (pendingPromotion) {
      setPendingPromotion(null);
      return;
    }
    const undone = game.undo();
    if (undone) {
      setFen(game.fen());
      setSelectedSquare(null);
      setDragSourceSquare(null);
      setDragOverSquare(null);
      setIllegalNotice(null);
    }
  };

  const handleReset = () => {
    gameRef.current.reset();
    setFen(gameRef.current.fen());
    setSelectedSquare(null);
    setDragSourceSquare(null);
    setDragOverSquare(null);
    setPendingPromotion(null);
    setIllegalNotice(null);
  };

  const handleFlip = () => {
    setOrientation((prev) => (prev === 'white' ? 'black' : 'white'));
  };

  // Status text (strictly rule-based, zero engine eval or win probabilities)
  const turnLabel = snapshot.turn === 'w' ? 'White to move' : 'Black to move';
  let statusHeading = turnLabel;
  let statusDetail = 'Drag a piece or click to select and move.';
  let statusTone: 'neutral' | 'check' | 'terminal' = 'neutral';

  if (snapshot.isCheckmate) {
    const winner = snapshot.turn === 'w' ? 'Black' : 'White';
    statusHeading = `Checkmate — ${winner} wins`;
    statusDetail = 'No legal moves remain for the side in check.';
    statusTone = 'terminal';
  } else if (snapshot.isStalemate) {
    statusHeading = 'Stalemate — Draw';
    statusDetail = 'The side to move is not in check but has no legal moves.';
    statusTone = 'terminal';
  } else if (snapshot.isInsufficient) {
    statusHeading = 'Draw — Insufficient material';
    statusDetail = 'Neither side has sufficient material to deliver checkmate.';
    statusTone = 'terminal';
  } else if (snapshot.isThreefold) {
    statusHeading = 'Draw — Threefold repetition';
    statusDetail = 'The same position has occurred three times.';
    statusTone = 'terminal';
  } else if (snapshot.isFiftyMoves) {
    statusHeading = 'Draw — 50-move rule';
    statusDetail = 'Fifty consecutive moves elapsed without a pawn move or capture.';
    statusTone = 'terminal';
  } else if (snapshot.isDraw) {
    statusHeading = 'Draw';
    statusDetail = 'Game drawn under standard chess rules.';
    statusTone = 'terminal';
  } else if (snapshot.inCheck) {
    statusHeading = `${snapshot.turn === 'w' ? 'White' : 'Black'} is in check`;
    statusDetail = 'Only moves that resolve the check are legal.';
    statusTone = 'check';
  }

  // Order ranks & files according to board orientation
  const rankIndices = orientation === 'white' ? [0, 1, 2, 3, 4, 5, 6, 7] : [7, 6, 5, 4, 3, 2, 1, 0];
  const fileIndices = orientation === 'white' ? [0, 1, 2, 3, 4, 5, 6, 7] : [7, 6, 5, 4, 3, 2, 1, 0];

  const topCaptures = orientation === 'white' ? snapshot.capturedByBlack : snapshot.capturedByWhite;
  const topCapturesColor: Color = orientation === 'white' ? 'w' : 'b';
  const topSideLabel = orientation === 'white' ? 'Black captures' : 'White captures';

  const bottomCaptures = orientation === 'white' ? snapshot.capturedByWhite : snapshot.capturedByBlack;
  const bottomCapturesColor: Color = orientation === 'white' ? 'b' : 'w';
  const bottomSideLabel = orientation === 'white' ? 'White captures' : 'Black captures';

  return (
    <div className="bg-white border border-rule p-5 sm:p-7">
      <div className="grid lg:grid-cols-12 gap-8 items-start">
        {/* Left column: Captured strip + Interactive 8x8 Board + Captured strip */}
        <div className="lg:col-span-7 flex flex-col items-center">
          <div className="w-full max-w-[520px]">
            {/* Top captured pieces row */}
            <div className="flex items-center justify-between gap-2 min-h-[28px] px-1 mb-1.5 text-xs text-ink-muted">
              <span className="font-medium text-ink-secondary">{topSideLabel}</span>
              <div className="flex flex-wrap items-center gap-0.5 justify-end min-h-[22px]" aria-label={`${topSideLabel}: ${topCaptures.length > 0 ? topCaptures.map((t) => PIECE_NAME[t]).join(', ') : 'none'}`}>
                {topCaptures.length === 0 ? (
                  <span className="text-[11px] text-ink-muted">—</span>
                ) : (
                  topCaptures.map((t, idx) => (
                    <span key={`${t}-${idx}`} className="w-5 h-5 inline-flex items-center justify-center">
                      <ChessPieceSvg type={t} color={topCapturesColor} />
                    </span>
                  ))
                )}
              </div>
            </div>

            {/* 8x8 Chessboard container */}
            <div className="relative w-full aspect-square border border-ink/70 bg-[#9d9485] select-none">
              <div
                role="grid"
                aria-label="Interactive chessboard"
                className="grid grid-cols-8 grid-rows-8 w-full h-full"
              >
                {rankIndices.map((rIdx, visualRow) =>
                  fileIndices.map((cIdx, visualCol) => {
                    const square = `${FILES[cIdx]}${RANKS[rIdx]}` as Square;
                    const piece = snapshot.board[rIdx][cIdx];
                    const isLight = (rIdx + cIdx) % 2 === 0;
                    const isSelected = selectedSquare === square;
                    const isLegalTarget = legalMovesFromActive.has(square);
                    const isLastMoveSquare =
                      snapshot.lastMove?.from === square || snapshot.lastMove?.to === square;
                    const isCheckedKing = snapshot.checkedKingSquare === square;
                    const isDragOver = dragOverSquare === square;
                    const canInteract =
                      Boolean(piece && piece.color === snapshot.turn) && !snapshot.isGameOver;

                    // Base warm alabaster & slate-stone square tones
                    let bgClass = isLight ? 'bg-[#f1ece2]' : 'bg-[#9d9485]';
                    if (isLastMoveSquare) {
                      bgClass = isLight ? 'bg-[#e6d7b8]' : 'bg-[#9f8964]';
                    }
                    if (isSelected) {
                      bgClass = isLight ? 'bg-[#ced9ee]' : 'bg-[#6c82ac]';
                    }

                    const ariaDesc = piece
                      ? `${square} ${piece.color === 'w' ? 'White' : 'Black'} ${PIECE_NAME[piece.type]}${isLegalTarget ? ', legal capture' : ''}${isSelected ? ', selected' : ''}`
                      : `${square} empty${isLegalTarget ? ', legal move' : ''}`;

                    return (
                      <button
                        key={square}
                        type="button"
                        role="gridcell"
                        aria-label={ariaDesc}
                        aria-pressed={isSelected}
                        draggable={canInteract}
                        onClick={() => handleSquareClick(square)}
                        onDragStart={(e) => handleDragStart(e, square)}
                        onDragOver={(e) => handleDragOver(e, square)}
                        onDragLeave={() => {
                          if (dragOverSquare === square) setDragOverSquare(null);
                        }}
                        onDrop={(e) => handleDrop(e, square)}
                        onDragEnd={handleDragEnd}
                        className={`relative w-full h-full flex items-center justify-center p-[6%] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-lapis ${bgClass} ${
                          isDragOver ? 'ring-2 ring-inset ring-lapis' : ''
                        } ${
                          canInteract
                            ? 'cursor-grab active:cursor-grabbing hover:brightness-[0.97]'
                            : isLegalTarget
                              ? 'cursor-pointer hover:brightness-[0.96]'
                              : 'cursor-default'
                        }`}
                      >
                        {/* Check highlight glow */}
                        {isCheckedKing && (
                          <span
                            aria-hidden="true"
                            className="absolute inset-0 pointer-events-none"
                            style={{
                              background:
                                'radial-gradient(circle, rgba(166, 52, 42, 0.72) 0%, rgba(166, 52, 42, 0.25) 68%, transparent 100%)',
                            }}
                          />
                        )}

                        {/* Coordinate labels strictly along bottom rank & left file */}
                        {visualCol === 0 && (
                          <span
                            aria-hidden="true"
                            className={`absolute top-0.5 left-1 font-mono text-[9px] sm:text-[10px] leading-none font-medium pointer-events-none ${
                              isLight ? 'text-[#68625c]' : 'text-[#f1ece2]'
                            }`}
                          >
                            {RANKS[rIdx]}
                          </span>
                        )}
                        {visualRow === 7 && (
                          <span
                            aria-hidden="true"
                            className={`absolute bottom-0.5 right-1 font-mono text-[9px] sm:text-[10px] leading-none font-medium pointer-events-none ${
                              isLight ? 'text-[#68625c]' : 'text-[#f1ece2]'
                            }`}
                          >
                            {FILES[cIdx]}
                          </span>
                        )}

                        {/* Piece graphic */}
                        {piece && (
                          <ChessPieceSvg
                            type={piece.type}
                            color={piece.color}
                            className={`relative z-10 w-full h-full pointer-events-none transition-transform duration-100 ${
                              dragSourceSquare === square ? 'opacity-45 scale-95' : 'opacity-100'
                            }`}
                          />
                        )}

                        {/* Legal move destination indicators */}
                        {isLegalTarget && !piece && (
                          <span
                            aria-hidden="true"
                            className="relative z-10 w-[28%] h-[28%] rounded-full bg-lapis/55 pointer-events-none"
                          />
                        )}
                        {isLegalTarget && piece && (
                          <span
                            aria-hidden="true"
                            className="absolute inset-[5%] rounded-full border-[3px] border-lapis/70 pointer-events-none z-20"
                          />
                        )}
                      </button>
                    );
                  })
                )}
              </div>

              {/* Inline pawn promotion picker */}
              {pendingPromotion && (
                <div
                  role="dialog"
                  aria-label="Choose pawn promotion piece"
                  className="absolute inset-0 z-30 bg-ink/40 flex items-center justify-center p-4"
                >
                  <div className="bg-white border border-ink p-4 shadow-lg max-w-xs w-full">
                    <div className="font-serif text-sm font-medium text-ink text-center">
                      Promote pawn to
                    </div>
                    <div className="mt-3 grid grid-cols-4 gap-2">
                      {PROMOTION_PIECES.map((pt) => (
                        <button
                          key={pt}
                          type="button"
                          onClick={() => executeMove(pendingPromotion.from, pendingPromotion.to, pt)}
                          aria-label={`Promote to ${PIECE_NAME[pt]}`}
                          className="p-2 bg-paper border border-rule hover:border-lapis hover:bg-lapis-soft transition-colors cursor-pointer flex flex-col items-center gap-1"
                        >
                          <span className="w-9 h-9">
                            <ChessPieceSvg type={pt} color={pendingPromotion.color} />
                          </span>
                          <span className="text-[10px] font-mono text-ink-secondary">
                            {PIECE_NAME[pt]}
                          </span>
                        </button>
                      ))}
                    </div>
                    <button
                      type="button"
                      onClick={() => setPendingPromotion(null)}
                      className="mt-3 w-full py-1.5 text-xs text-ink-secondary hover:text-ink border border-rule bg-paper cursor-pointer"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* Bottom captured pieces row */}
            <div className="flex items-center justify-between gap-2 min-h-[28px] px-1 mt-1.5 text-xs text-ink-muted">
              <span className="font-medium text-ink-secondary">{bottomSideLabel}</span>
              <div className="flex flex-wrap items-center gap-0.5 justify-end min-h-[22px]" aria-label={`${bottomSideLabel}: ${bottomCaptures.length > 0 ? bottomCaptures.map((t) => PIECE_NAME[t]).join(', ') : 'none'}`}>
                {bottomCaptures.length === 0 ? (
                  <span className="text-[11px] text-ink-muted">—</span>
                ) : (
                  bottomCaptures.map((t, idx) => (
                    <span key={`${t}-${idx}`} className="w-5 h-5 inline-flex items-center justify-center">
                      <ChessPieceSvg type={t} color={bottomCapturesColor} />
                    </span>
                  ))
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Right column: Status, Controls, Move History, Research Separation Note */}
        <div className="lg:col-span-5 flex flex-col gap-5">
          {/* Turn / Game State readout */}
          <div className="border-b border-rule pb-4">
            <div className="flex items-center gap-2.5">
              <span
                aria-hidden="true"
                className={`w-3.5 h-3.5 border border-ink/70 shrink-0 ${
                  snapshot.turn === 'w' ? 'bg-[#faf8f4]' : 'bg-[#23201e]'
                }`}
              />
              <h3
                role="status"
                aria-live="polite"
                className={`font-serif text-xl font-medium ${
                  statusTone === 'check'
                    ? 'text-bronze'
                    : statusTone === 'terminal'
                      ? 'text-lapis'
                      : 'text-ink'
                }`}
              >
                {statusHeading}
              </h3>
            </div>
            <p className="mt-1.5 text-xs text-ink-secondary leading-relaxed">
              {statusDetail}
            </p>
            {illegalNotice && (
              <p
                role="alert"
                className="mt-2.5 text-xs text-bronze bg-paper border border-bronze/40 px-3 py-2"
              >
                {illegalNotice}
              </p>
            )}
          </div>

          {/* Controls */}
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={handleUndo}
              disabled={snapshot.historyVerbose.length === 0 && !pendingPromotion}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium bg-paper text-ink border border-rule hover:border-ink-muted disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <Undo2 className="w-3.5 h-3.5" aria-hidden="true" />
              Undo
            </button>
            <button
              type="button"
              onClick={handleReset}
              disabled={snapshot.historyVerbose.length === 0 && !pendingPromotion}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium bg-paper text-ink border border-rule hover:border-ink-muted disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              Reset
            </button>
            <button
              type="button"
              onClick={handleFlip}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium bg-paper text-ink border border-rule hover:border-ink-muted transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <ArrowLeftRight className="w-3.5 h-3.5" aria-hidden="true" />
              Flip board ({orientation === 'white' ? 'White' : 'Black'} bottom)
            </button>
          </div>

          {/* Move History (Algebraic Notation) */}
          <div className="border border-rule bg-paper/50">
            <div className="px-3.5 py-2 border-b border-rule flex items-baseline justify-between gap-2">
              <span className="font-serif text-sm font-medium text-ink">
                Move History (SAN)
              </span>
              <span className="font-mono text-[11px] text-ink-muted tabular-nums">
                {snapshot.historyVerbose.length} {snapshot.historyVerbose.length === 1 ? 'ply' : 'plies'}
              </span>
            </div>
            <div
              ref={historyScrollRef}
              className="max-h-[240px] overflow-y-auto px-3.5 py-2"
            >
              {snapshot.movePairs.length === 0 ? (
                <p className="text-xs text-ink-muted py-4 text-center">
                  No moves played yet. Make a legal opening move for White.
                </p>
              ) : (
                <table className="w-full text-xs font-mono tabular-nums border-collapse">
                  <thead>
                    <tr className="text-ink-muted border-b border-rule/80 text-left">
                      <th className="py-1 pr-2 font-normal w-10">#</th>
                      <th className="py-1 px-2 font-sans font-medium">White</th>
                      <th className="py-1 pl-2 font-sans font-medium">Black</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule/50">
                    {snapshot.movePairs.map((pair, idx) => {
                      const isLatestWhite =
                        idx === snapshot.movePairs.length - 1 && !pair.black;
                      const isLatestBlack =
                        idx === snapshot.movePairs.length - 1 && Boolean(pair.black);
                      return (
                        <tr key={pair.num}>
                          <td className="py-1.5 pr-2 text-ink-muted">{pair.num}.</td>
                          <td
                            className={`py-1.5 px-2 ${
                              isLatestWhite
                                ? 'font-semibold text-lapis'
                                : 'text-ink'
                            }`}
                          >
                            {pair.white.san}
                          </td>
                          <td
                            className={`py-1.5 pl-2 ${
                              isLatestBlack
                                ? 'font-semibold text-lapis'
                                : 'text-ink'
                            }`}
                          >
                            {pair.black ? pair.black.san : ''}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </div>

          {/* Strict research separation notice */}
          <div className="pt-3 border-t border-rule text-xs text-ink-secondary leading-relaxed space-y-1.5">
            <p className="font-medium text-ink">Independent Demonstration</p>
            <p>
              This interactive board enforces standard chess rules locally via{' '}
              <code className="font-mono text-[11px]">chess.js</code>. It includes no chess engine,
              displays no position evaluations or win probabilities, and has no connection to the
              rating-difference models in Sections 04–10.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
