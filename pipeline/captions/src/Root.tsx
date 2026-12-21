import React from 'react';
import {Composition} from 'remotion';
import {Captions, CaptionProps} from './Captions';

const defaults: CaptionProps = {total: 3, fps: 30, capY: 1080, maxWidth: 820, groups: []};

export const RemotionRoot: React.FC = () => (
  <Composition
    id="Captions"
    component={Captions}
    width={1080}
    height={1920}
    fps={30}
    durationInFrames={90}
    defaultProps={defaults}
    calculateMetadata={({props}) => ({
      fps: props.fps,
      durationInFrames: Math.max(1, Math.ceil(props.total * props.fps)),
    })}
  />
);
