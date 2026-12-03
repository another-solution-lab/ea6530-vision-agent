"""Durable in-app notifications for confirmed video events."""
from sqlite3 import Connection


def install(db: Connection):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id INTEGER NOT NULL UNIQUE REFERENCES events(id) ON DELETE CASCADE,
            created_at REAL NOT NULL
        );
        CREATE TRIGGER IF NOT EXISTS notify_confirmed_insert AFTER INSERT ON events
        WHEN NEW.state='confirmed' BEGIN
            INSERT OR IGNORE INTO notifications(event_id,created_at)
            VALUES(NEW.id,strftime('%s','now'));
        END;
        CREATE TRIGGER IF NOT EXISTS notify_confirmed_update AFTER UPDATE OF state ON events
        WHEN NEW.state='confirmed' AND OLD.state!='confirmed' BEGIN
            INSERT OR IGNORE INTO notifications(event_id,created_at)
            VALUES(NEW.id,strftime('%s','now'));
        END;
        INSERT OR IGNORE INTO notifications(event_id,created_at)
        SELECT e.id,f.ts FROM events e JOIN frames f ON f.id=e.best
        WHERE e.state='confirmed' AND NOT EXISTS (
            SELECT 1 FROM notifications n WHERE n.event_id=e.id
        ) ORDER BY f.ts,e.id;
    """)


def recent(db: Connection):
    return [dict(row) for row in db.execute("""
        SELECT n.id,n.event_id,n.created_at,r.name AS rule_name,s.name AS source
        FROM notifications n JOIN events e ON e.id=n.event_id
        JOIN rules r ON r.id=e.rule JOIN runs s ON s.id=e.run
        WHERE e.state='confirmed' ORDER BY n.id DESC LIMIT 80
    """)]
