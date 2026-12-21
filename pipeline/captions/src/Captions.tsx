import React from 'react';
import {AbsoluteFill, interpolate, spring, staticFile, useCurrentFrame, useVideoConfig} from 'remotion';
import {loadFont} from '@remotion/fonts';
import {fitText} from '@remotion/layout-utils';

const FAMILY = 'Tajawal';
const WEIGHT = '800';
// Tajawal ExtraBold from @fontsource/tajawal (copied into public/ by `npm run fonts`): Arabic and Latin subsets.
loadFont({family: FAMILY, url: staticFile('tajawal-arabic-800.woff2'), weight: WEIGHT, format: 'woff2'});
loadFont({family: FAMILY, url: staticFile('tajawal-latin-800.woff2'), weight: WEIGHT, format: 'woff2'});

export type Word = {w: string; t0: number; t1: number};
export type Group = {
  start: number;        // seconds, absolute in the final video
  end: number;
  speaker: string;
  color: string;        // speaker colour, used for the active word and the name tag
  first: boolean;       // first group of a dialogue line: the name tag pops in
  lineStart: number;    // start of the dialogue line (name tag stays for the whole line)
  lineEnd: number;
  words: Word[];        // t0/t1 absolute seconds
};
export type CaptionProps = {total: number; fps: number; capY: number; maxWidth: number; groups: Group[]};

const OUTLINE = '#0b0b12';

const NameTag: React.FC<{g: Group; t: number; fps: number}> = ({g, t, fps}) => {
  const f = Math.round((t - g.lineStart) * fps);
  const pop = spring({frame: f, fps, config: {damping: 11, stiffness: 210, mass: 0.6}});
  const out = interpolate(t, [g.lineEnd - 0.12, g.lineEnd], [1, 0], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  return (
    <div
      style={{
        alignSelf: 'center',
        marginBottom: 18,
        padding: '6px 30px 10px',
        borderRadius: 999,
        background: g.color,
        border: `6px solid ${OUTLINE}`,
        boxShadow: '0 8px 0 rgba(0,0,0,0.45)',
        color: OUTLINE,
        fontFamily: FAMILY,
        fontWeight: 800,
        fontSize: 46,
        lineHeight: 1.15,
        transform: `scale(${0.4 + 0.6 * pop}) rotate(${(1 - pop) * -8}deg)`,
        opacity: Math.min(pop * 1.4, 1) * out,
      }}
    >
      {g.speaker}
    </div>
  );
};

export const Captions: React.FC<CaptionProps> = ({groups, capY, maxWidth}) => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const t = frame / fps;
  const g = groups.find((x) => t >= x.start && t < x.end);
  if (!g) {
    return <AbsoluteFill />;
  }
  const text = g.words.map((w) => w.w).join(' ');
  const {fontSize: fitted} = fitText({text, withinWidth: maxWidth, fontFamily: FAMILY, fontWeight: WEIGHT});
  const size = Math.max(62, Math.min(112, fitted));
  const enter = spring({frame: Math.round((t - g.start) * fps), fps, config: {damping: 13, stiffness: 190, mass: 0.7}});
  const leave = interpolate(t, [g.end - 0.08, g.end], [1, 0.0], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const activeIdx = g.words.findIndex((w, i) => t >= w.t0 && (i === g.words.length - 1 || t < g.words[i + 1].t0));
  return (
    <AbsoluteFill>
      <div
        style={{
          position: 'absolute',
          top: capY,
          left: 0,
          right: 0,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
        }}
      >
        {g.speaker ? <NameTag g={g} t={t} fps={fps} /> : null}
        <div
          dir="rtl"
          style={{
            display: 'flex',
            flexDirection: 'row',
            flexWrap: 'nowrap',
            justifyContent: 'center',
            alignItems: 'center',
            gap: size * 0.34,
            maxWidth: maxWidth + 120,
            transform: `translateY(${(1 - enter) * 60}px) scale(${0.7 + 0.3 * enter})`,
            opacity: Math.min(enter * 1.6, 1) * leave,
          }}
        >
          {g.words.map((w, i) => {
            const active = i === activeIdx;
            const said = activeIdx >= 0 && i < activeIdx;
            const hit = spring({frame: Math.round((t - w.t0) * fps), fps, config: {damping: 9, stiffness: 260, mass: 0.5}});
            const bump = active ? 1 + 0.16 * hit - 0.06 * Math.max(0, hit - 1) : 1;
            return (
              <span
                key={i}
                style={{
                  display: 'inline-block',
                  fontFamily: FAMILY,
                  fontWeight: 800,
                  fontSize: size,
                  lineHeight: 1.25,
                  color: active ? g.color : '#ffffff',
                  opacity: active || said ? 1 : 0.9,
                  WebkitTextStroke: `${Math.round(size * 0.13)}px ${OUTLINE}`,
                  paintOrder: 'stroke fill',
                  textShadow: `0 ${Math.round(size * 0.09)}px 0 rgba(0,0,0,0.55)`,
                  transform: `scale(${bump}) translateY(${active ? -6 * hit : 0}px) rotate(${active ? (1 - Math.min(hit, 1)) * 6 : 0}deg)`,
                }}
              >
                {w.w}
              </span>
            );
          })}
        </div>
      </div>
    </AbsoluteFill>
  );
};
