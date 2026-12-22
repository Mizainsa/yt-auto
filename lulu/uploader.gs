// Lulu's Little Mischief (@LuluLittleMischief) — the channel's uploader.
// Runs as a Google Apps Script project on the channel's own Google account (lululittlemischief@gmail.com) and touches
// no other channel. Every 30 minutes it reads the newest finished Short from the public lulu-out branch of
// Mizainsa/yt-auto (written by .github/workflows/lulu-short.yml) and publishes it on this channel exactly once.
// Needs the YouTube Data API v3 advanced service (identifier: YouTube). Run setup() once.
var RAW = 'https://raw.githubusercontent.com/Mizainsa/yt-auto/lulu-out/';
var MAX_AGE_HOURS = 48;

function setup() {
  ScriptApp.getProjectTriggers().forEach(function (t) { ScriptApp.deleteTrigger(t); });
  ScriptApp.newTrigger('publishLatest').timeBased().everyMinutes(30).create();
  var msg = publishLatest();
  Logger.log(msg);
  return msg;
}

function prop_(k) { return PropertiesService.getScriptProperties().getProperty(k); }
function setProp_(k, v) { PropertiesService.getScriptProperties().setProperty(k, v); }

function fetch_(name) {
  var r = UrlFetchApp.fetch(RAW + name + '?t=' + Date.now(), {muteHttpExceptions: true, followRedirects: true});
  if (r.getResponseCode() === 404) return null;
  if (r.getResponseCode() !== 200) throw new Error(name + ': HTTP ' + r.getResponseCode());
  return r;
}

function hex_(bytes) {
  return bytes.map(function (b) { return ('0' + (b & 0xff).toString(16)).slice(-2); }).join('');
}

function tags_(list) {
  var out = [], total = 0;
  (list || []).forEach(function (t) {
    t = String(t).replace(/^#/, '').replace(/[<>,]/g, '').trim();
    if (!t || total + t.length + 1 > 450) return;
    out.push(t);
    total += t.length + 1;
  });
  return out;
}

function publishLatest() {
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(10000)) return 'busy';
  try {
    var m = fetch_('meta.json');
    if (!m) return 'no Short yet';
    var meta = JSON.parse(m.getContentText());
    var done = JSON.parse(prop_('UPLOADED') || '[]');
    if (done.indexOf(meta.sha256) >= 0) return 'already published: ' + meta.title;
    var ageHours = (Date.now() - new Date(meta.made_at).getTime()) / 3600000;
    if (ageHours > MAX_AGE_HOURS) return 'too old to publish: ' + meta.title;
    var v = fetch_('short.mp4');
    if (!v) return 'video not there yet';
    var blob = v.getBlob().setContentType('video/mp4').setName('short.mp4');
    if (hex_(Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256, blob.getBytes())) !== meta.sha256) {
      return 'the video and its details do not match yet (GitHub cache); next try in 30 minutes';
    }
    var resource = {
      snippet: {
        title: String(meta.title).slice(0, 100),
        description: String(meta.description || '').slice(0, 4900),
        tags: tags_(meta.tags),
        categoryId: '23',
        defaultLanguage: 'en',
        defaultAudioLanguage: 'en'
      },
      status: {privacyStatus: 'public', selfDeclaredMadeForKids: false, containsSyntheticMedia: false, embeddable: true}
    };
    var res = YouTube.Videos.insert(resource, 'snippet,status', blob);
    done.unshift(meta.sha256);
    setProp_('UPLOADED', JSON.stringify(done.slice(0, 300)));
    var link = 'https://youtube.com/shorts/' + res.id;
    setProp_('LAST_PUBLISHED', JSON.stringify({title: meta.title, id: res.id, link: link, at: new Date().toISOString()}));
    return 'published: ' + meta.title + ' ' + link;
  } catch (err) {
    setProp_('LAST_ERROR', JSON.stringify({at: new Date().toISOString(), text: String(err.message || err)}));
    throw err;
  } finally {
    lock.releaseLock();
  }
}
