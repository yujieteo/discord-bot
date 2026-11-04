
CREATE TABLE IF NOT EXISTS awards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recipient INTEGER NOT NULL,
    name TEXT NOT NULL COLLATE NOCASE,
    sender INTEGER NOT NULL,
    given_on TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS records (
    user_id INTEGER PRIMARY KEY,
    wins INTEGER NOT NULL DEFAULT 0,
    losses INTEGER NOT NULL DEFAULT 0,
    draws INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS rivalries (
    low INTEGER NOT NULL,
    high INTEGER NOT NULL,
    low_wins INTEGER NOT NULL DEFAULT 0,
    high_wins INTEGER NOT NULL DEFAULT 0,
    last_winner INTEGER,
    PRIMARY KEY (low, high)
);
CREATE TABLE IF NOT EXISTS verdicts (
    user_id INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    n INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, verdict)
);
CREATE TABLE IF NOT EXISTS capy (
    guild_id INTEGER PRIMARY KEY,
    hp INTEGER NOT NULL,
    since INTEGER NOT NULL,
    wish TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capy_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    hp INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS capy_kills (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    n INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (guild_id, user_id)
);
CREATE TABLE IF NOT EXISTS capy_beg (
    guild_id INTEGER PRIMARY KEY,
    channel_id INTEGER NOT NULL,
    last_beg INTEGER,
    step INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS capy_combo (
    guild_id INTEGER PRIMARY KEY,
    step INTEGER NOT NULL,
    last_gift INTEGER NOT NULL,
    user_id INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS capy_grudge (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    ends INTEGER,
    PRIMARY KEY (guild_id, user_id)
);
CREATE TABLE IF NOT EXISTS capy_faints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER,
    fainted INTEGER NOT NULL,
    channel_id INTEGER,
    sue_at INTEGER,
    told INTEGER NOT NULL DEFAULT 0,
    sued INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS capy_news (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    at INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capy_diary (
    guild_id INTEGER PRIMARY KEY,
    day TEXT NOT NULL,
    post_at INTEGER
);
CREATE TABLE IF NOT EXISTS capy_dream (
    guild_id INTEGER PRIMARY KEY,
    wake INTEGER NOT NULL,
    at INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS aura_titles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    score INTEGER NOT NULL,
    description TEXT NOT NULL,
    at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS market_stocks (
    guild_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    price REAL NOT NULL,
    uses INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (guild_id, emoji_id)
);
CREATE TABLE IF NOT EXISTS market_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    tick INTEGER NOT NULL,
    price REAL NOT NULL,
    uses INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS market_history_emoji
    ON market_history (guild_id, emoji_id, tick);
CREATE TABLE IF NOT EXISTS market_ticks (
    guild_id INTEGER PRIMARY KEY,
    tick INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS market_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    change REAL NOT NULL,
    at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS market_shares (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    n INTEGER NOT NULL,
    PRIMARY KEY (guild_id, user_id, emoji_id)
);
CREATE TABLE IF NOT EXISTS wallets (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    cash REAL NOT NULL,
    earned REAL NOT NULL,
    paid_at INTEGER NOT NULL,
    PRIMARY KEY (guild_id, user_id)
);
CREATE TABLE IF NOT EXISTS bets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    ticker TEXT NOT NULL,
    title TEXT NOT NULL,
    side TEXT NOT NULL,
    n INTEGER NOT NULL,
    price REAL NOT NULL,
    mark REAL NOT NULL,
    open INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS market_buys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    n INTEGER NOT NULL,
    price REAL NOT NULL,
    at INTEGER NOT NULL,
    reactions INTEGER NOT NULL DEFAULT 0,
    caught_at INTEGER,
    judged INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS market_shorts (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    n INTEGER NOT NULL,
    collateral REAL NOT NULL,
    proceeds REAL NOT NULL,
    channel_id INTEGER NOT NULL,
    PRIMARY KEY (guild_id, user_id, emoji_id)
);
CREATE TABLE IF NOT EXISTS market_channels (
    guild_id INTEGER PRIMARY KEY,
    channel_id INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS ipos (
    guild_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    ends INTEGER NOT NULL,
    PRIMARY KEY (guild_id, emoji_id)
);
CREATE TABLE IF NOT EXISTS ipo_bids (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    price REAL NOT NULL,
    n INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS predict_markets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    question TEXT NOT NULL,
    author INTEGER,
    opened INTEGER NOT NULL,
    closes INTEGER NOT NULL,
    line INTEGER,
    day TEXT,
    q_yes REAL NOT NULL DEFAULT 0,
    q_no REAL NOT NULL DEFAULT 0,
    case_ends INTEGER,
    result TEXT
);
CREATE TABLE IF NOT EXISTS predict_positions (
    market_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    side TEXT NOT NULL,
    shares REAL NOT NULL,
    cost REAL NOT NULL,
    PRIMARY KEY (market_id, user_id, side)
);
CREATE TABLE IF NOT EXISTS predict_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    text TEXT NOT NULL
);

INSERT INTO wallets VALUES (1, 2, 1000, 0, 1793790876);
INSERT INTO market_stocks VALUES (1, 12, 101.25, 7);
INSERT INTO market_shares VALUES (1, 2, 12, 3);
INSERT INTO market_shorts VALUES (1, 2, 12, 2, 300, 320, 10);
INSERT INTO ipos VALUES (1, 13, 1793794476);
INSERT INTO ipo_bids (guild_id, emoji_id, user_id, price, n) VALUES (1, 13, 2, 120, 5);
INSERT INTO bets (guild_id,user_id,channel_id,ticker,title,side,n,price,mark) VALUES
 (1,2,10,'KXBTC-25','Bitcoin above 100k?','yes',100,0.42,0.5);
INSERT INTO predict_markets (guild_id,channel_id,kind,question,opened,closes,q_yes,q_no)
 VALUES (1,10,'proposal','will sam finish the project',1793790876,1793877276,166.36,0);
INSERT INTO predict_positions VALUES (1,2,'yes',166.36,100);
INSERT INTO predict_evidence (market_id,user_id,text) VALUES (1,2,'sam sent the zip.');
INSERT INTO records VALUES (1,4,3,2);
INSERT INTO rivalries VALUES (1,2,4,3,1);
INSERT INTO awards (recipient,name,sender,given_on) VALUES (1,'Best Excuse',2,'2026-11-01');
INSERT INTO verdicts VALUES (1,'GUILTY',2);
INSERT INTO capy VALUES (1,100,1793790876,'a watermelon');
INSERT INTO capy_log (guild_id,user_id,kind,text,hp) VALUES (1,2,'gift','a melon',40);
INSERT INTO capy_kills VALUES (1,2,1);
INSERT INTO capy_grudge VALUES (1,2,1793877276);
INSERT INTO capy_faints (guild_id,user_id,fainted,channel_id,sue_at) VALUES (1,2,1793790876,10,1793794476);
INSERT INTO capy_news (guild_id,at,text) VALUES (1,1793790876,'Sam won a duel against Alex.');
INSERT INTO aura_titles (guild_id,user_id,title,score,description,at) VALUES
 (1,2,'Damp Duke of the Pond',10,'hugged a duck',1793790876);
CREATE TABLE answers (text TEXT PRIMARY KEY);
INSERT INTO answers VALUES ('Yes');
