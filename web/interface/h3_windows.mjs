/**
 * Where MiniMax H3 context windows fall over a clip made of timed prompts, in frames at 24 fps.
 * Matches the layout MiniMax H3 Context Window Prompts samples with.
 */

/** The node that samples timed prompts in context windows. */
export const WINDOW_NODE_ID = "WASMiniMaxH3ContextWindowPrompts";

// The model's grid: 17 frames a chunk after a lead of 5, and 5 latents a chunk after a lead of 2.
const CLIP_FRAMES = 17;
const CLIP_LEAD = 5;
const CLIP_TOKENS = 5;
const TOKEN_LEAD = 2;

// Frames each latent of a chunk covers after its first, which covers one.
const LATENT_FRAMES = 4;

/**
 * The clip length on the model's grid closest to a frame count.
 *
 * @param {number} frames - Frames asked for.
 * @returns {number} A count of the form `17k + 5`.
 */
function snapped(frames) {
  return Math.max(0, Math.round((frames - CLIP_LEAD) / CLIP_FRAMES)) * CLIP_FRAMES + CLIP_LEAD;
}

/**
 * Video latents a frame count occupies.
 *
 * @param {number} frames - A frame count.
 * @returns {number} The latent count.
 */
function latentsFor(frames) {
  return frames <= CLIP_LEAD ? TOKEN_LEAD : Math.floor((frames - CLIP_LEAD) / CLIP_FRAMES) * CLIP_TOKENS + TOKEN_LEAD;
}

/**
 * Frames a count of video latents covers, counted from the start of a chunk.
 *
 * @param {number} latents - A latent count.
 * @returns {number} The frame count.
 */
function framesIn(latents) {
  const whole = Math.floor(latents / CLIP_TOKENS);
  const rest = latents - whole * CLIP_TOKENS;
  return whole * CLIP_FRAMES + (rest ? 1 + (rest - 1) * LATENT_FRAMES : 0);
}

/**
 * The context windows over a clip.
 *
 * @param {number[]} lengths - Frames each prompt plays for, in order.
 * @param {number} contextLength - Frames in a window.
 * @param {number} contextOverlap - Frames neighbouring windows share.
 * @returns {{frames: number, windows: number[][]}} The clip's frames, and each window as
 *   `[start, end]` frames, end exclusive.
 */
export function windowsOver(lengths, contextLength, contextOverlap) {
  const asked = lengths.reduce((sum, each) => sum + Math.max(1, Math.round(Number(each) || 0)), 0);
  const frames = snapped(asked);
  const latents = latentsFor(frames);
  const length = latentsFor(Math.round(Number(contextLength) || 0));
  const overlap = Math.min(latentsFor(Math.round(Number(contextOverlap) || 0)), length - CLIP_TOKENS);
  const starts = [];
  if (latents <= length) starts.push(0);
  else {
    for (let start = 0; start < latents; start += length - overlap) {
      if (start + length >= latents) {
        starts.push(latents - length);
        break;
      }
      starts.push(start);
    }
  }
  return {
    frames,
    windows: starts.map((first) => [framesIn(first), framesIn(Math.min(latents, first + length))]),
  };
}
