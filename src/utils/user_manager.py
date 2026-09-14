"""
학번 기반 개인화 저장 관리자 (User Manager) - 3단계 강화 버전

변경 사항:
- weak_topics 테이블에 weakness_type, last_studied_at 컬럼 추가
- 기존 DB 자동 마이그레이션 (데이터 유지)
- 취약 주제 구조화: topic + weakness_type + wrong_count + correct_count + last_studied_at
- weakness_type 자동 분류: 오답률 기반
- Python 3.12+ sqlite3 datetime adapter DeprecationWarning 방지
"""

import json
import sqlite3
import os
from datetime import datetime
from typing import Dict, List, Any


def _now_str() -> str:
    """
    Python 3.12+ sqlite3 DeprecationWarning 방지용.
    sqlite에 datetime 객체를 직접 넣지 않고 문자열로 저장합니다.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ═══════════════════════════════════════════════════════════════════════════
# 1. weakness_type 분류 함수
# ═══════════════════════════════════════════════════════════════════════════

def _classify_weakness_type(
    incorrect_count: int,
    total_attempts: int,
    weakness_rate: float,
) -> str:
    """
    오답 패턴을 분석하여 취약 유형을 분류합니다.

    기준:
    - 시도 횟수가 적으면 "학습 부족"
    - 오답률 80% 이상: "심각한 취약"
    - 오답률 60~80%: "반복 오답"
    - 오답률 50~60%: "이해 부족"
    """
    if total_attempts <= 1:
        return "학습 부족"

    if weakness_rate >= 80:
        return "심각한 취약"

    if weakness_rate >= 60:
        return "반복 오답"

    return "이해 부족"


# ═══════════════════════════════════════════════════════════════════════════
# 2. UserManager 클래스
# ═══════════════════════════════════════════════════════════════════════════

class UserManager:
    """학번 기반 사용자 데이터 관리 클래스"""

    def __init__(self, db_path: str = "./user_data.db", use_json: bool = False):
        self.db_path = db_path
        self.use_json = use_json
        self.json_data: Dict[str, Dict[str, Any]] = {}

        if use_json:
            self._init_json_storage()
        else:
            self._init_sqlite_db()
            self._migrate_sqlite_db()

    # ───────────────────────────────────────────────
    # 초기화 / 마이그레이션
    # ───────────────────────────────────────────────

    def _init_json_storage(self):
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, "r", encoding="utf-8") as f:
                    self.json_data = json.load(f)
            except json.JSONDecodeError:
                self.json_data = {}
        else:
            self.json_data = {}
            self._save_json()

    def _init_sqlite_db(self):
        """SQLite DB 초기화"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                student_id TEXT PRIMARY KEY,
                name TEXT,
                major TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT,
                role TEXT,
                content TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES users(student_id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS quiz_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT,
                topic TEXT,
                score INTEGER,
                total_score INTEGER,
                is_correct BOOLEAN,
                date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES users(student_id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS weak_topics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT,
                topic TEXT,
                incorrect_count INTEGER DEFAULT 0,
                correct_count INTEGER DEFAULT 0,
                total_attempts INTEGER DEFAULT 0,
                weakness_rate REAL DEFAULT 0.0,
                weakness_type TEXT DEFAULT '학습 부족',
                last_studied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES users(student_id),
                UNIQUE(student_id, topic)
            )
        """)

        conn.commit()
        conn.close()

    def _migrate_sqlite_db(self):
        """
        기존 DB에 새 컬럼이 없으면 자동으로 추가합니다.
        기존 데이터는 유지됩니다.

        SQLite 주의:
        ALTER TABLE ADD COLUMN에서는 DEFAULT CURRENT_TIMESTAMP 같은
        non-constant default를 사용할 수 없습니다.
        따라서 last_studied_at은 컬럼만 추가한 뒤 UPDATE로 값을 채웁니다.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("PRAGMA table_info(weak_topics)")
        existing_columns = {row[1] for row in cursor.fetchall()}

        if "correct_count" not in existing_columns:
            cursor.execute(
                "ALTER TABLE weak_topics ADD COLUMN correct_count INTEGER DEFAULT 0"
            )

        if "weakness_type" not in existing_columns:
            cursor.execute(
                "ALTER TABLE weak_topics ADD COLUMN weakness_type TEXT DEFAULT '학습 부족'"
            )

        if "last_studied_at" not in existing_columns:
            cursor.execute(
                "ALTER TABLE weak_topics ADD COLUMN last_studied_at TIMESTAMP"
            )

            cursor.execute(
                """
                UPDATE weak_topics
                SET last_studied_at = ?
                WHERE last_studied_at IS NULL
                """,
                (_now_str(),),
            )

        conn.commit()
        conn.close()

    def _save_json(self):
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)

        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(self.json_data, f, ensure_ascii=False, indent=2)

    # ───────────────────────────────────────────────
    # 사용자 데이터 로드
    # ───────────────────────────────────────────────

    def load_user(self, student_id: str) -> Dict[str, Any]:
        if self.use_json:
            return self._load_user_json(student_id)

        return self._load_user_sqlite(student_id)

    def _load_user_sqlite(self, student_id: str) -> Dict[str, Any]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM users WHERE student_id = ?",
            (student_id,),
        )

        if not cursor.fetchone():
            cursor.execute(
                """
                INSERT INTO users (student_id, created_at, updated_at)
                VALUES (?, ?, ?)
                """,
                (student_id, _now_str(), _now_str()),
            )
            conn.commit()

        cursor.execute(
            """
            SELECT role, content, timestamp FROM chat_history
            WHERE student_id = ?
            ORDER BY timestamp ASC
            """,
            (student_id,),
        )

        chat_history = [
            {
                "role": row[0],
                "content": row[1],
                "timestamp": row[2],
            }
            for row in cursor.fetchall()
        ]

        cursor.execute(
            """
            SELECT topic, score, total_score, is_correct, date FROM quiz_results
            WHERE student_id = ?
            ORDER BY date DESC
            """,
            (student_id,),
        )

        quiz_results = [
            {
                "topic": row[0],
                "score": row[1],
                "total_score": row[2],
                "is_correct": bool(row[3]),
                "date": row[4],
            }
            for row in cursor.fetchall()
        ]

        cursor.execute(
            """
            SELECT topic, incorrect_count, correct_count, total_attempts,
                   weakness_rate, weakness_type, last_studied_at
            FROM weak_topics
            WHERE student_id = ?
            ORDER BY weakness_rate DESC
            """,
            (student_id,),
        )

        weak_topics = [
            {
                "topic": row[0],
                "incorrect_count": row[1],
                "correct_count": row[2] if row[2] is not None else 0,
                "total_attempts": row[3],
                "weakness_rate": row[4],
                "weakness_type": row[5] if row[5] else "학습 부족",
                "last_studied_at": row[6],
            }
            for row in cursor.fetchall()
        ]

        conn.close()

        stats = self._calculate_stats(quiz_results, weak_topics)

        return {
            "student_id": student_id,
            "chat_history": chat_history,
            "quiz_results": quiz_results,
            "weak_topics": weak_topics,
            "stats": stats,
        }

    def _load_user_json(self, student_id: str) -> Dict[str, Any]:
        if student_id not in self.json_data:
            self.json_data[student_id] = {
                "student_id": student_id,
                "chat_history": [],
                "quiz_results": [],
                "weak_topics": [],
                "created_at": _now_str(),
            }
            self._save_json()

        user_data = self.json_data[student_id]
        quiz_results = user_data.get("quiz_results", [])
        weak_topics = user_data.get("weak_topics", [])
        stats = self._calculate_stats(quiz_results, weak_topics)

        return {
            "student_id": student_id,
            "chat_history": user_data.get("chat_history", []),
            "quiz_results": quiz_results,
            "weak_topics": weak_topics,
            "stats": stats,
        }

    def _calculate_stats(
        self,
        quiz_results: List[dict],
        weak_topics: List[dict],
    ) -> Dict[str, Any]:
        if not quiz_results:
            return {
                "total_quizzes": 0,
                "correct_count": 0,
                "accuracy_rate": 0.0,
                "weak_topic_count": 0,
                "avg_weakness_rate": 0.0,
            }

        correct_count = sum(
            1 for q in quiz_results
            if q.get("is_correct", False)
        )
        accuracy_rate = (correct_count / len(quiz_results)) * 100

        weak_topic_count = len(weak_topics)
        avg_weakness_rate = (
            sum(w["weakness_rate"] for w in weak_topics) / weak_topic_count
            if weak_topics else 0
        )

        return {
            "total_quizzes": len(quiz_results),
            "correct_count": correct_count,
            "accuracy_rate": round(accuracy_rate, 2),
            "weak_topic_count": weak_topic_count,
            "avg_weakness_rate": round(avg_weakness_rate, 2),
        }

    # ───────────────────────────────────────────────
    # 대화 기록 저장
    # ───────────────────────────────────────────────

    def save_chat_message(self, student_id: str, role: str, content: str):
        if self.use_json:
            self._save_chat_message_json(student_id, role, content)
        else:
            self._save_chat_message_sqlite(student_id, role, content)

    def _save_chat_message_sqlite(
        self,
        student_id: str,
        role: str,
        content: str,
    ):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO chat_history (student_id, role, content, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (student_id, role, content, _now_str()),
        )

        conn.commit()
        conn.close()

    def _save_chat_message_json(
        self,
        student_id: str,
        role: str,
        content: str,
    ):
        if student_id not in self.json_data:
            self.json_data[student_id] = {
                "student_id": student_id,
                "chat_history": [],
                "quiz_results": [],
                "weak_topics": [],
                "created_at": _now_str(),
            }

        self.json_data[student_id]["chat_history"].append({
            "role": role,
            "content": content,
            "timestamp": _now_str(),
        })

        self._save_json()

    # ───────────────────────────────────────────────
    # 퀴즈 결과 저장 및 취약 주제 분석
    # ───────────────────────────────────────────────

    def save_quiz_result(
        self,
        student_id: str,
        topic: str,
        score: int,
        total_score: int,
        is_correct: bool,
    ):
        if self.use_json:
            self._save_quiz_result_json(
                student_id,
                topic,
                score,
                total_score,
                is_correct,
            )
        else:
            self._save_quiz_result_sqlite(
                student_id,
                topic,
                score,
                total_score,
                is_correct,
            )

        self._update_weak_topics(student_id, topic, is_correct)

    def _save_quiz_result_sqlite(
        self,
        student_id: str,
        topic: str,
        score: int,
        total_score: int,
        is_correct: bool,
    ):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO quiz_results
                (student_id, topic, score, total_score, is_correct, date)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (student_id, topic, score, total_score, is_correct, _now_str()),
        )

        conn.commit()
        conn.close()

    def _save_quiz_result_json(
        self,
        student_id: str,
        topic: str,
        score: int,
        total_score: int,
        is_correct: bool,
    ):
        if student_id not in self.json_data:
            self.json_data[student_id] = {
                "student_id": student_id,
                "chat_history": [],
                "quiz_results": [],
                "weak_topics": [],
                "created_at": _now_str(),
            }

        self.json_data[student_id]["quiz_results"].append({
            "topic": topic,
            "score": score,
            "total_score": total_score,
            "is_correct": is_correct,
            "date": _now_str(),
        })

        self._save_json()

    def _update_weak_topics(self, student_id: str, topic: str, is_correct: bool):
        if self.use_json:
            self._update_weak_topics_json(student_id, topic, is_correct)
        else:
            self._update_weak_topics_sqlite(student_id, topic, is_correct)

    def _update_weak_topics_sqlite(
        self,
        student_id: str,
        topic: str,
        is_correct: bool,
    ):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT COUNT(*),
                   SUM(CASE WHEN is_correct = 0 THEN 1 ELSE 0 END),
                   SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END)
            FROM quiz_results
            WHERE student_id = ? AND topic = ?
            """,
            (student_id, topic),
        )

        row = cursor.fetchone()
        total_attempts = row[0] if row[0] else 0
        incorrect_count = row[1] if row[1] else 0
        correct_count = row[2] if row[2] else 0

        if total_attempts == 0:
            conn.close()
            return

        weakness_rate = (incorrect_count / total_attempts) * 100
        weakness_type = _classify_weakness_type(
            incorrect_count,
            total_attempts,
            weakness_rate,
        )
        now = _now_str()

        cursor.execute(
            """
            INSERT INTO weak_topics
                (student_id, topic, incorrect_count, correct_count,
                 total_attempts, weakness_rate, weakness_type,
                 last_studied_at, last_updated)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(student_id, topic) DO UPDATE SET
                incorrect_count = ?,
                correct_count = ?,
                total_attempts = ?,
                weakness_rate = ?,
                weakness_type = ?,
                last_studied_at = ?,
                last_updated = ?
            """,
            (
                student_id,
                topic,
                incorrect_count,
                correct_count,
                total_attempts,
                weakness_rate,
                weakness_type,
                now,
                now,
                incorrect_count,
                correct_count,
                total_attempts,
                weakness_rate,
                weakness_type,
                now,
                now,
            ),
        )

        conn.commit()
        conn.close()

    def _update_weak_topics_json(
        self,
        student_id: str,
        topic: str,
        is_correct: bool,
    ):
        if student_id not in self.json_data:
            return

        quiz_results = self.json_data[student_id].get("quiz_results", [])
        topic_results = [
            q for q in quiz_results
            if q["topic"] == topic
        ]

        if not topic_results:
            return

        total_attempts = len(topic_results)
        incorrect_count = sum(
            1 for q in topic_results
            if not q.get("is_correct", False)
        )
        correct_count = total_attempts - incorrect_count
        weakness_rate = (incorrect_count / total_attempts) * 100
        weakness_type = _classify_weakness_type(
            incorrect_count,
            total_attempts,
            weakness_rate,
        )
        now = _now_str()

        weak_topics = self.json_data[student_id].get("weak_topics", [])
        existing = next(
            (w for w in weak_topics if w["topic"] == topic),
            None,
        )

        if existing:
            existing["incorrect_count"] = incorrect_count
            existing["correct_count"] = correct_count
            existing["total_attempts"] = total_attempts
            existing["weakness_rate"] = weakness_rate
            existing["weakness_type"] = weakness_type
            existing["last_studied_at"] = now
            existing["last_updated"] = now
        else:
            weak_topics.append({
                "topic": topic,
                "incorrect_count": incorrect_count,
                "correct_count": correct_count,
                "total_attempts": total_attempts,
                "weakness_rate": weakness_rate,
                "weakness_type": weakness_type,
                "last_studied_at": now,
                "last_updated": now,
            })

        self.json_data[student_id]["weak_topics"] = weak_topics
        self._save_json()

    # ───────────────────────────────────────────────
    # 취약 주제 조회
    # ───────────────────────────────────────────────

    def get_weak_topics(
        self,
        student_id: str,
        threshold: float = 50.0,
    ) -> List[dict]:
        user_data = self.load_user(student_id)
        weak_topics = user_data["weak_topics"]
        filtered = [
            w for w in weak_topics
            if w["weakness_rate"] >= threshold
        ]

        return sorted(
            filtered,
            key=lambda x: x["weakness_rate"],
            reverse=True,
        )

    def get_learning_summary(self, student_id: str) -> str:
        user_data = self.load_user(student_id)
        stats = user_data["stats"]
        weak_topics = user_data["weak_topics"]

        lines = [
            "[학습 현황 요약]",
            f"- 총 퀴즈 풀이: {stats['total_quizzes']}문제",
            f"- 평균 정확도: {stats['accuracy_rate']}%",
            f"- 취약 주제 수: {stats['weak_topic_count']}개",
        ]

        if weak_topics:
            lines.append("\n[복습이 필요한 주제]")

            for w in weak_topics[:5]:
                lines.append(
                    f"  • {w['topic']} — 오답률 {w['weakness_rate']:.1f}% "
                    f"({w['weakness_type']}) / "
                    f"마지막 학습: {str(w.get('last_studied_at', ''))[:10]}"
                )
        else:
            lines.append("\n- 아직 누적된 취약 주제가 없습니다.")

        return "\n".join(lines)

    # ───────────────────────────────────────────────
    # 데이터 삭제
    # ───────────────────────────────────────────────

    def delete_user(self, student_id: str):
        if self.use_json:
            if student_id in self.json_data:
                del self.json_data[student_id]
                self._save_json()

            return

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            "DELETE FROM chat_history WHERE student_id = ?",
            (student_id,),
        )
        cursor.execute(
            "DELETE FROM quiz_results WHERE student_id = ?",
            (student_id,),
        )
        cursor.execute(
            "DELETE FROM weak_topics WHERE student_id = ?",
            (student_id,),
        )
        cursor.execute(
            "DELETE FROM users WHERE student_id = ?",
            (student_id,),
        )

        conn.commit()
        conn.close()


# ═══════════════════════════════════════════════════════════════════════════
# 테스트
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("📊 실제 학습 결과 확인")
    print("=" * 70)

    manager = UserManager("./user_data.db", use_json=False)

    student_id = "202192019"

    print(manager.get_learning_summary(student_id))

    weak = manager.get_weak_topics(student_id, threshold=30.0)

    print("\n[취약 주제 상세]")
    for w in weak:
        print(f"  {w}")