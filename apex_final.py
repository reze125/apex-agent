#!/usr/bin/env python3
"""
Ultimate APEX Agent - OMEGA Edition (Single File)
=================================================
GPU 없이 구동 가능한 최강의 AI 에이전트.

All Features Combined (Claude + Gemini + GPT):
1. Memory: MemGPT (Core/Working) + KùzuDB (Graph) + Hybrid Search (Vector/BM25/Rerank)
2. Reasoning: Instructor + ReAct + Reflexion + Planning
3. Tools: Python REPL + Sandbox File I/O + Web Search + Calculator
4. Security: Path Traversal Protection + Code Injection Prevention
5. SSOT: SQLite-based execution logging (audit trail)
6. Modes: Run (task) + Chat (interactive) + Demo + History

Usage:
    python apex_final.py run "your task here"
    python apex_final.py chat
    python apex_final.py demo
    python apex_final.py history

Credits:
    Claude's APEX (ReAct, Reflexion, Planning, MemGPT)
    + Gemini's Hyper-APEX (KùzuDB, Hybrid Search, Instructor, Python REPL)
    + GPT's APEX-MAX (SSOT SQLite logging)
"""

import os
import sys
import json
import asyncio
import io
import contextlib
import re
import argparse
import sqlite3
import secrets
from datetime import datetime
from typing import List, Dict, Any, Optional, Callable, Type, TypeVar
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum

# Pydantic for structured output
from pydantic import BaseModel, Field

# Optional: Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ==========================================
# 0. Configuration & Dependency Check
# ==========================================

class Config:
    """Global Configuration"""
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
    
    # Models
    MODEL_GROQ = "llama-3.3-70b-versatile"
    MODEL_CLAUDE = "claude-sonnet-4-20250514"
    MODEL_LOCAL = "llama3.2"
    
    # Paths
    BASE_DIR = Path("./apex_data").resolve()
    WORKSPACE_DIR = Path("./apex_workspace").resolve()
    DB_PATH = Path("./apex_data/ssot.sqlite").resolve()
    
    # Agent Settings
    MAX_ITERATIONS = 15
    REFLECTION_THRESHOLD = 3  # Reflect after N consecutive failures
    PLANNING_THRESHOLD = 5    # Plan if complexity >= N
    VERBOSE = True

# Ensure directories exist
Config.BASE_DIR.mkdir(parents=True, exist_ok=True)
Config.WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# SSOT - Single Source of Truth (SQLite)
# ==========================================

class SSOT:
    """
    SQLite-based execution logging.
    Records all tasks, steps, decisions, and actions for audit trail.
    """
    
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'created',
            final_answer TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            completed_at TEXT DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS iterations (
            id TEXT PRIMARY KEY,
            task_id TEXT NOT NULL,
            iteration_num INTEGER NOT NULL,
            thought TEXT NOT NULL,
            action_type TEXT NOT NULL,
            action_input TEXT NOT NULL,
            observation TEXT DEFAULT '',
            success INTEGER DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY(task_id) REFERENCES tasks(id)
        );
        CREATE TABLE IF NOT EXISTS reflections (
            id TEXT PRIMARY KEY,
            task_id TEXT NOT NULL,
            what_went_wrong TEXT NOT NULL,
            key_insight TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(task_id) REFERENCES tasks(id)
        );
        """)
        self.conn.commit()

    def _new_id(self, prefix: str) -> str:
        return f"{prefix}_{secrets.token_hex(6)}"

    def _utc_now(self) -> str:
        return datetime.utcnow().isoformat()

    def create_task(self, title: str) -> str:
        """Create new task, return task_id"""
        task_id = self._new_id("task")
        self.conn.execute(
            "INSERT INTO tasks(id, title, status, created_at) VALUES(?,?,?,?)",
            (task_id, title[:500], "running", self._utc_now())
        )
        self.conn.commit()
        return task_id

    def log_iteration(self, task_id: str, iteration_num: int, thought: str, 
                      action_type: str, action_input: str) -> str:
        """Log iteration BEFORE execution"""
        iter_id = self._new_id("iter")
        self.conn.execute(
            "INSERT INTO iterations(id, task_id, iteration_num, thought, action_type, action_input, created_at) VALUES(?,?,?,?,?,?,?)",
            (iter_id, task_id, iteration_num, thought[:1000], action_type, action_input[:2000], self._utc_now())
        )
        self.conn.commit()
        return iter_id

    def update_iteration(self, iter_id: str, observation: str, success: bool):
        """Update iteration AFTER execution"""
        self.conn.execute(
            "UPDATE iterations SET observation=?, success=? WHERE id=?",
            (observation[:3000], 1 if success else 0, iter_id)
        )
        self.conn.commit()

    def log_reflection(self, task_id: str, what_went_wrong: str, key_insight: str):
        """Log reflection"""
        ref_id = self._new_id("ref")
        self.conn.execute(
            "INSERT INTO reflections(id, task_id, what_went_wrong, key_insight, created_at) VALUES(?,?,?,?,?)",
            (ref_id, task_id, what_went_wrong[:1000], key_insight[:1000], self._utc_now())
        )
        self.conn.commit()

    def complete_task(self, task_id: str, status: str, final_answer: str = ""):
        """Mark task as completed"""
        self.conn.execute(
            "UPDATE tasks SET status=?, final_answer=?, completed_at=? WHERE id=?",
            (status, final_answer[:5000], self._utc_now(), task_id)
        )
        self.conn.commit()

    def get_task_history(self, task_id: str) -> Dict[str, Any]:
        """Get full task history"""
        task = self.conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        iterations = self.conn.execute(
            "SELECT * FROM iterations WHERE task_id=? ORDER BY iteration_num", (task_id,)
        ).fetchall()
        reflections = self.conn.execute(
            "SELECT * FROM reflections WHERE task_id=?", (task_id,)
        ).fetchall()
        
        return {
            "task": dict(task) if task else None,
            "iterations": [dict(i) for i in iterations],
            "reflections": [dict(r) for r in reflections]
        }

    def get_recent_tasks(self, limit: int = 10) -> List[Dict]:
        """Get recent tasks"""
        rows = self.conn.execute(
            "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

# ==========================================
# Dependency Checks
# ==========================================

# Vector DB + Search
try:
    from qdrant_client import QdrantClient, models
    from fastembed import TextEmbedding
    from rank_bm25 import BM25Okapi
    from flashrank import Ranker, RerankRequest
    VECTOR_AVAILABLE = True
except ImportError:
    VECTOR_AVAILABLE = False

# Knowledge Graph
try:
    import kuzu
    KUZU_AVAILABLE = True
except ImportError:
    KUZU_AVAILABLE = False

# LLM Clients
try:
    import instructor
    from groq import AsyncGroq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

try:
    import aiohttp
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False

T = TypeVar('T', bound=BaseModel)


# ==========================================
# 1. Structured Output Models
# ==========================================

class ActionType(str, Enum):
    """Available agent actions"""
    SEARCH_KNOWLEDGE = "search_knowledge"
    SAVE_KNOWLEDGE = "save_knowledge"
    ADD_GRAPH = "add_graph"
    USE_TOOL = "use_tool"
    FINAL_ANSWER = "final_answer"


class ThoughtAction(BaseModel):
    """ReAct: Thought + Action decision"""
    thought: str = Field(..., description="Step-by-step reasoning about the current state")
    action: ActionType = Field(..., description="The next action to take")
    action_input: str = Field(..., description="Input for the action")
    confidence: float = Field(default=0.8, ge=0, le=1, description="Confidence 0-1")


class KnowledgeTriplet(BaseModel):
    """Knowledge Graph Triple"""
    subject: str
    predicate: str
    object: str


class ExtractedTriplets(BaseModel):
    """Extracted knowledge triplets"""
    triplets: List[Dict[str, str]] = Field(default_factory=list)


class ReflectionResult(BaseModel):
    """Reflexion: Self-critique result"""
    what_went_wrong: str = Field(..., description="What failed")
    why_it_failed: str = Field(..., description="Root cause")
    what_to_do_differently: str = Field(..., description="Improvement")
    key_insight: str = Field(..., description="Main learning")


class TaskPlan(BaseModel):
    """Task decomposition plan"""
    goal: str
    complexity: int = Field(..., ge=1, le=10)
    steps: List[str]


class ComplexityScore(BaseModel):
    """Task complexity assessment"""
    score: int = Field(..., ge=1, le=10)
    reason: str


# ==========================================
# 2. Memory System
# ==========================================

def escape_cypher(text: str) -> str:
    """Sanitize text for Cypher queries"""
    if not text:
        return ""
    return text.replace('"', '\\"').replace("'", "\\'").replace("\n", " ")


@dataclass
class CoreMemory:
    """Core Memory - Always in LLM context (MemGPT)"""
    persona: str = ""
    user_info: str = ""
    max_chars: int = 2000
    
    def to_prompt(self) -> str:
        return f"""<core_memory>
<persona>{self.persona[:self.max_chars]}</persona>
<user_info>{self.user_info[:self.max_chars]}</user_info>
</core_memory>"""

    def append_user_info(self, info: str):
        self.user_info = (self.user_info + "\n" + info)[-self.max_chars:]


@dataclass
class WorkingMemory:
    """Working Memory - Session state (MemGPT)"""
    messages: List[str] = field(default_factory=list)
    max_messages: int = 20
    
    def add(self, message: str):
        self.messages.append(message)
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
    
    def get_recent(self, n: int = 5) -> List[str]:
        return self.messages[-n:]
    
    def clear(self):
        self.messages = []


class GraphMemory:
    """Knowledge Graph using KùzuDB"""
    
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.conn = None
        self.fallback_data: List[Dict] = []
        
        if KUZU_AVAILABLE:
            try:
                db_path.mkdir(parents=True, exist_ok=True)
                self.db = kuzu.Database(str(db_path))
                self.conn = kuzu.Connection(self.db)
                self._init_schema()
            except Exception as e:
                print(f"⚠️ KùzuDB error: {e}")
        else:
            self._load_fallback()

    def _init_schema(self):
        try:
            self.conn.execute("CREATE NODE TABLE Entity(name STRING, PRIMARY KEY(name))")
            self.conn.execute("CREATE REL TABLE RelatedTo(FROM Entity TO Entity, predicate STRING)")
        except RuntimeError:
            pass  # Already exists

    def _load_fallback(self):
        fallback_file = self.db_path / "graph_fallback.json"
        if fallback_file.exists():
            with open(fallback_file, "r") as f:
                self.fallback_data = json.load(f)

    def _save_fallback(self):
        self.db_path.mkdir(parents=True, exist_ok=True)
        fallback_file = self.db_path / "graph_fallback.json"
        with open(fallback_file, "w") as f:
            json.dump(self.fallback_data[-5000:], f)

    def add_triplet(self, t: KnowledgeTriplet):
        """Add knowledge triplet"""
        if self.conn:
            s, p, o = escape_cypher(t.subject), escape_cypher(t.predicate), escape_cypher(t.object)
            try:
                self.conn.execute(f'CREATE (e:Entity {{name: "{s}"}})')
            except:
                pass
            try:
                self.conn.execute(f'CREATE (e:Entity {{name: "{o}"}})')
            except:
                pass
            try:
                self.conn.execute(f'MATCH (a:Entity), (b:Entity) WHERE a.name="{s}" AND b.name="{o}" CREATE (a)-[:RelatedTo {{predicate: "{p}"}}]->(b)')
            except:
                pass
        else:
            self.fallback_data.append({"subject": t.subject, "predicate": t.predicate, "object": t.object})
            self._save_fallback()

    def get_relations(self, entity: str, limit: int = 15) -> List[str]:
        """Get relationships for an entity"""
        results = []
        
        if self.conn:
            safe_e = escape_cypher(entity)
            query = f'MATCH (a:Entity)-[r:RelatedTo]->(b:Entity) WHERE a.name CONTAINS "{safe_e}" OR b.name CONTAINS "{safe_e}" RETURN a.name, r.predicate, b.name LIMIT {limit}'
            try:
                resp = self.conn.execute(query)
                while resp.has_next():
                    row = resp.get_next()
                    results.append(f"{row[0]} --[{row[1]}]--> {row[2]}")
            except:
                pass
        else:
            entity_lower = entity.lower()
            for t in self.fallback_data:
                if entity_lower in t["subject"].lower() or entity_lower in t["object"].lower():
                    results.append(f"{t['subject']} --[{t['predicate']}]--> {t['object']}")
                    if len(results) >= limit:
                        break
        
        return results


class HybridVectorMemory:
    """SOTA Hybrid Search: Vector + BM25 + Rerank"""
    
    def __init__(self, db_path: Path, collection_name: str = "apex_memory"):
        self.db_path = db_path
        self.collection_name = collection_name
        self.client = None
        self.embedder = None
        self.reranker = None
        self.documents: List[str] = []
        self.bm25 = None
        self.fallback_data: List[str] = []
        
        if VECTOR_AVAILABLE:
            try:
                db_path.mkdir(parents=True, exist_ok=True)
                print("🧠 Loading BGE Embedding Model...")
                self.embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
                
                cache_dir = db_path / ".cache"
                cache_dir.mkdir(exist_ok=True)
                self.reranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2", cache_dir=str(cache_dir))
                
                self.client = QdrantClient(path=str(db_path / "qdrant"))
                
                if not self.client.collection_exists(collection_name):
                    self.client.create_collection(
                        collection_name,
                        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
                    )
                
                # Load BM25 corpus
                self._load_bm25_corpus()
            except Exception as e:
                print(f"⚠️ Vector DB error: {e}")
        else:
            self._load_fallback()

    def _load_bm25_corpus(self):
        try:
            res, _ = self.client.scroll(self.collection_name, limit=5000, with_payload=True)
            self.documents = [p.payload.get('content', '') for p in res if p.payload]
            if self.documents:
                self.bm25 = BM25Okapi([d.lower().split() for d in self.documents])
        except:
            pass

    def _load_fallback(self):
        fallback_file = self.db_path / "vector_fallback.json"
        if fallback_file.exists():
            with open(fallback_file, "r") as f:
                self.fallback_data = json.load(f)

    def _save_fallback(self):
        self.db_path.mkdir(parents=True, exist_ok=True)
        fallback_file = self.db_path / "vector_fallback.json"
        with open(fallback_file, "w") as f:
            json.dump(self.fallback_data[-10000:], f)

    def save(self, content: str, metadata: Dict = None):
        """Save content to vector store"""
        if self.client and self.embedder:
            vec = list(self.embedder.embed([content]))[0]
            point_id = abs(hash(content + datetime.now().isoformat())) % (2**63)
            
            payload = metadata or {}
            payload["content"] = content
            payload["timestamp"] = datetime.now().isoformat()
            
            self.client.upsert(
                self.collection_name,
                points=[models.PointStruct(id=point_id, vector=vec.tolist(), payload=payload)]
            )
            
            self.documents.append(content)
            self.bm25 = BM25Okapi([d.lower().split() for d in self.documents])
        else:
            self.fallback_data.append(content)
            self._save_fallback()

    def search(self, query: str, top_k: int = 5) -> List[str]:
        """Hybrid Search: Vector + BM25 + Rerank"""
        if not self.client or not self.embedder:
            # Fallback
            results = [d for d in self.fallback_data if query.lower() in d.lower()]
            return results[:top_k]
        
        if not self.documents:
            return []
        
        candidates = set()
        
        # 1. Vector Search
        try:
            q_vec = list(self.embedder.embed([query]))[0]
            vec_res = self.client.search(self.collection_name, query_vector=q_vec.tolist(), limit=top_k * 2)
            for r in vec_res:
                if r.payload and 'content' in r.payload:
                    candidates.add(r.payload['content'])
        except:
            pass
        
        # 2. BM25 Search
        if self.bm25:
            try:
                bm25_res = self.bm25.get_top_n(query.lower().split(), self.documents, n=top_k * 2)
                candidates.update(bm25_res)
            except:
                pass
        
        if not candidates:
            return []
        
        # 3. Rerank
        try:
            ranked = self.reranker.rank(RerankRequest(query=query, passages=[{"text": c} for c in candidates]))
            return [r['text'] for r in ranked[:top_k]]
        except:
            return list(candidates)[:top_k]


class MemorySystem:
    """Unified Memory System"""
    
    DEFAULT_PERSONA = """You are Ultimate APEX, the most advanced autonomous AI agent.

## Capabilities
- Multi-step reasoning (ReAct: Think → Act → Observe)
- Self-reflection and learning from mistakes (Reflexion)
- Long-term memory with hybrid search
- Knowledge graph for relationship reasoning
- Python code execution
- File operations (sandboxed)
- Web search

## Rules
1. Think step-by-step before acting
2. Use tools when needed (python_repl for calculations/code)
3. Save important learnings to memory
4. Reflect on failures to improve
5. Provide clear final answers"""

    def __init__(self, base_path: Path):
        self.core = CoreMemory(persona=self.DEFAULT_PERSONA)
        self.working = WorkingMemory()
        self.graph = GraphMemory(base_path / "graph")
        self.vector = HybridVectorMemory(base_path / "vector")
        
        # Load saved state
        self.state_file = base_path / "memory_state.json"
        self._load_state()

    def _load_state(self):
        if self.state_file.exists():
            with open(self.state_file, "r") as f:
                state = json.load(f)
                self.core.user_info = state.get("user_info", "")

    def _save_state(self):
        with open(self.state_file, "w") as f:
            json.dump({"user_info": self.core.user_info}, f)

    def get_context(self, query: str) -> str:
        """Get full memory context for LLM"""
        vec_res = self.vector.search(query, top_k=3)
        graph_res = self.graph.get_relations(query)
        recent = self.working.get_recent(5)
        
        return f"""{self.core.to_prompt()}

<archival_memory>
[Semantic Search]
{chr(10).join(vec_res) if vec_res else "No results"}

[Knowledge Graph]
{chr(10).join(graph_res) if graph_res else "No relations"}

[Recent Actions]
{chr(10).join(recent) if recent else "None"}
</archival_memory>"""

    def save_knowledge(self, content: str) -> str:
        self.vector.save(content)
        return f"Saved: {content[:50]}..."

    def save_triplet(self, triplet: KnowledgeTriplet) -> str:
        self.graph.add_triplet(triplet)
        return f"Graph: {triplet.subject} --[{triplet.predicate}]--> {triplet.object}"

    def update_user_info(self, info: str):
        self.core.append_user_info(info)
        self._save_state()


# ==========================================
# 3. Tools & Sandbox
# ==========================================

class SandboxError(Exception):
    """Sandbox security violation"""
    pass


class Sandbox:
    """Secure sandbox for file operations"""
    
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.blocked_patterns = [".env", ".git", "__pycache__", ".ssh", ".aws", "id_rsa", "credentials", "secret", "password"]

    def _safe_path(self, path: str) -> Path:
        """Validate and resolve path within sandbox"""
        if Path(path).is_absolute():
            target = Path(path).resolve()
        else:
            target = (self.root / path).resolve()
        
        # Check sandbox boundary
        try:
            target.relative_to(self.root)
        except ValueError:
            raise SandboxError(f"Access denied: Path must be within {self.root}")
        
        # Check blocked patterns
        path_str = str(target).lower()
        for pattern in self.blocked_patterns:
            if pattern in path_str:
                raise SandboxError(f"Access denied: Blocked pattern '{pattern}'")
        
        return target

    def read_file(self, path: str, max_size: int = 100000) -> str:
        safe_path = self._safe_path(path)
        if not safe_path.exists():
            return f"ERROR: File not found: {path}"
        if safe_path.stat().st_size > max_size:
            return f"ERROR: File too large (max {max_size} bytes)"
        return safe_path.read_text(encoding='utf-8', errors='replace')

    def write_file(self, path: str, content: str) -> str:
        safe_path = self._safe_path(path)
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        safe_path.write_text(content, encoding='utf-8')
        return f"Written {len(content)} bytes to {path}"

    def list_dir(self, path: str = ".") -> str:
        safe_path = self._safe_path(path)
        if not safe_path.exists():
            return f"ERROR: Directory not found: {path}"
        items = []
        for item in safe_path.iterdir():
            prefix = "📁" if item.is_dir() else "📄"
            items.append(f"{prefix} {item.name}")
        return f"[{self.root}]\n" + "\n".join(sorted(items)[:50])


class PythonREPL:
    """Secure Python REPL with persistent state"""
    
    FORBIDDEN_PATTERNS = [
        'os.system', 'subprocess', 'shutil.rmtree', 'shutil.move',
        '__import__', 'eval(', 'exec(', 'compile(',
        'open(', 'builtins', '__builtins__',
        'globals()', 'locals()',
    ]
    
    def __init__(self):
        self.globals = {
            '__builtins__': {
                'print': print, 'len': len, 'range': range, 'str': str,
                'int': int, 'float': float, 'bool': bool, 'list': list,
                'dict': dict, 'set': set, 'tuple': tuple, 'type': type,
                'sum': sum, 'min': min, 'max': max, 'abs': abs, 'round': round,
                'sorted': sorted, 'reversed': reversed, 'enumerate': enumerate,
                'zip': zip, 'map': map, 'filter': filter,
                'True': True, 'False': False, 'None': None,
            }
        }
        # Add math functions
        import math
        self.globals['math'] = math

    def execute(self, code: str) -> str:
        """Execute Python code safely"""
        # Security check
        for pattern in self.FORBIDDEN_PATTERNS:
            if pattern in code:
                return f"ERROR: Forbidden pattern detected: {pattern}"
        
        # Capture output
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                # Try exec first (for statements)
                try:
                    exec(code, self.globals)
                except SyntaxError:
                    # Try eval for expressions
                    result = eval(code, self.globals)
                    if result is not None:
                        print(result)
            
            output = buf.getvalue()
            return output if output else "Executed successfully (no output)"
        except Exception as e:
            return f"ERROR: {type(e).__name__}: {e}"


class ToolRegistry:
    """Extensible tool registry"""
    
    def __init__(self, sandbox: Sandbox):
        self.sandbox = sandbox
        self.repl = PythonREPL()

    async def execute(self, tool_name: str, tool_input: str) -> str:
        """Execute a tool"""
        try:
            if tool_name == "python_repl":
                return self.repl.execute(tool_input)
            
            elif tool_name == "read_file":
                return self.sandbox.read_file(tool_input.strip())
            
            elif tool_name == "write_file":
                # Format: path|content
                if "|" in tool_input:
                    path, content = tool_input.split("|", 1)
                    return self.sandbox.write_file(path.strip(), content)
                return "ERROR: Format should be 'path|content'"
            
            elif tool_name == "list_files":
                return self.sandbox.list_dir(tool_input.strip() or ".")
            
            elif tool_name == "web_search":
                return await self._web_search(tool_input)
            
            elif tool_name == "calculate":
                return self._calculate(tool_input)
            
            elif tool_name == "current_time":
                return datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")
            
            else:
                return f"ERROR: Unknown tool: {tool_name}"
                
        except Exception as e:
            return f"ERROR: {e}"

    async def _web_search(self, query: str) -> str:
        """Web search using Tavily"""
        if not Config.TAVILY_API_KEY:
            return "ERROR: TAVILY_API_KEY not set. Get one at https://tavily.com"
        
        if not AIOHTTP_AVAILABLE:
            return "ERROR: aiohttp not installed"
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": Config.TAVILY_API_KEY,
                        "query": query,
                        "max_results": 5,
                        "include_answer": True
                    },
                    timeout=aiohttp.ClientTimeout(total=30)
                ) as resp:
                    data = await resp.json()
                    
                    results = []
                    if data.get("answer"):
                        results.append(f"📝 Answer: {data['answer']}")
                    
                    for r in data.get("results", [])[:5]:
                        results.append(f"🔗 {r['title']}: {r['content'][:150]}...")
                    
                    return "\n\n".join(results) if results else "No results found"
        except Exception as e:
            return f"ERROR: Web search failed - {e}"

    def _calculate(self, expression: str) -> str:
        """Safe math calculation"""
        allowed = set("0123456789+-*/.() ")
        if not all(c in allowed for c in expression):
            return "ERROR: Invalid characters in expression"
        try:
            result = eval(expression, {"__builtins__": {}}, {})
            return str(result)
        except Exception as e:
            return f"ERROR: {e}"

    def get_descriptions(self) -> str:
        return """Available Tools:
- python_repl(code): Execute Python code. Variables persist between calls. Use for calculations, data processing, etc.
- read_file(path): Read file contents from workspace.
- write_file(path|content): Write to file. Use '|' to separate path and content.
- list_files(path): List directory contents.
- web_search(query): Search the internet for current information.
- calculate(expression): Evaluate a math expression (e.g., "2 + 2 * 3").
- current_time(): Get current date and time."""


# ==========================================
# 4. Reasoning Engine
# ==========================================

class LLMError(Exception):
    """LLM request failed"""
    pass


class ReasoningEngine:
    """LLM-based reasoning with Instructor"""
    
    def __init__(self, persona: str):
        self.persona = persona
        self.client = None
        self.model = Config.MODEL_LOCAL
        
        if Config.GROQ_API_KEY and GROQ_AVAILABLE:
            try:
                self.client = instructor.from_groq(
                    AsyncGroq(api_key=Config.GROQ_API_KEY),
                    mode=instructor.Mode.JSON
                )
                self.model = Config.MODEL_GROQ
                print(f"✅ Reasoning Engine: Groq ({self.model})")
            except Exception as e:
                print(f"⚠️ Groq init failed: {e}")
        else:
            print(f"⚠️ No Groq API key. Using Ollama ({self.model})")

    async def think_and_act(self, context: str, task: str, tools_desc: str) -> ThoughtAction:
        """ReAct: Think step-by-step and decide action"""
        prompt = f"""{context}

CURRENT TASK:
{task}

{tools_desc}

INSTRUCTIONS:
1. Think step-by-step about what to do next
2. If you need to calculate or code, use 'use_tool' with tool name like: python_repl(your_code_here)
3. If you need current info, use 'use_tool' with: web_search(query)
4. If you learn something important, use 'save_knowledge'
5. When task is complete, use 'final_answer' with the complete answer

Decide the next step."""

        return await self._structured_call(prompt, ThoughtAction)

    async def reflect(self, task: str, actions: List[str], errors: List[str]) -> ReflectionResult:
        """Reflexion: Self-critique after failures"""
        prompt = f"""Analyze your recent failures:

TASK: {task}

RECENT ACTIONS:
{chr(10).join(actions[-5:])}

ERRORS:
{chr(10).join(errors[-5:])}

Reflect: What went wrong? Why? How to improve?"""

        return await self._structured_call(prompt, ReflectionResult)

    async def create_plan(self, task: str, context: str = "") -> TaskPlan:
        """Planning: Decompose task into steps"""
        prompt = f"""Create a step-by-step plan for this task.

TASK: {task}
{f"CONTEXT: {context}" if context else ""}

Break into concrete, verifiable steps. Rate complexity 1-10."""

        return await self._structured_call(prompt, TaskPlan)

    async def assess_complexity(self, task: str) -> int:
        """Assess task complexity (1-10)"""
        prompt = f"""Rate task complexity from 1 to 10.
TASK: {task}
Consider: steps needed, info gathering, code required, ambiguity."""

        try:
            result = await self._structured_call(prompt, ComplexityScore)
            return result.score
        except:
            return 5

    async def extract_triplets(self, text: str) -> List[KnowledgeTriplet]:
        """Extract knowledge triplets for graph"""
        prompt = f"""Extract knowledge triplets (subject, predicate, object) from this text.
Only extract clear, factual relationships.

TEXT: {text}

Examples:
- "Python is a programming language" → {{"subject": "Python", "predicate": "is_a", "object": "programming language"}}"""

        try:
            result = await self._structured_call(prompt, ExtractedTriplets)
            return [KnowledgeTriplet(**t) for t in result.triplets]
        except:
            return []

    async def _structured_call(self, prompt: str, response_model: Type[T]) -> T:
        """Get structured output using Instructor"""
        messages = [
            {"role": "system", "content": self.persona},
            {"role": "user", "content": prompt}
        ]
        
        if self.client:
            try:
                return await self.client.chat.completions.create(
                    model=self.model,
                    response_model=response_model,
                    messages=messages
                )
            except Exception as e:
                print(f"⚠️ Instructor failed: {e}")
        
        # Fallback to Ollama
        if OLLAMA_AVAILABLE:
            return await self._ollama_call(messages, response_model)
        
        raise LLMError("No LLM available")

    async def _ollama_call(self, messages: List[Dict], response_model: Type[T]) -> T:
        """Ollama fallback"""
        loop = asyncio.get_event_loop()
        
        def _call():
            # Add JSON instruction
            messages_copy = messages.copy()
            messages_copy.append({
                "role": "system",
                "content": f"Respond ONLY with valid JSON matching this schema: {response_model.model_json_schema()}"
            })
            
            res = ollama.chat(model=self.model, messages=messages_copy, format="json")
            return res['message']['content']
        
        content = await loop.run_in_executor(None, _call)
        return response_model.model_validate_json(content)

    async def complete(self, prompt: str) -> str:
        """Simple text completion"""
        messages = [
            {"role": "system", "content": self.persona},
            {"role": "user", "content": prompt}
        ]
        
        if self.client:
            try:
                # Use underlying Groq client directly
                response = await self.client.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=2000
                )
                return response.choices[0].message.content
            except:
                pass
        
        if OLLAMA_AVAILABLE:
            loop = asyncio.get_event_loop()
            def _call():
                res = ollama.chat(model=self.model, messages=messages)
                return res['message']['content']
            return await loop.run_in_executor(None, _call)
        
        raise LLMError("No LLM available")


# ==========================================
# 5. Agent Orchestrator
# ==========================================

@dataclass
class ExecutionContext:
    """Tracks execution state"""
    task: str
    iteration: int = 0
    thoughts: List[str] = field(default_factory=list)
    actions: List[Dict] = field(default_factory=list)
    observations: List[str] = field(default_factory=list)
    reflections: List[str] = field(default_factory=list)
    plan: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    success: bool = False
    final_answer: str = ""


class UltimateAPEXAgent:
    """
    Ultimate APEX Agent - Final Edition
    
    All features combined:
    - MemGPT Memory (Core/Working/Archival)
    - KùzuDB Knowledge Graph
    - Hybrid Search (Vector + BM25 + Rerank)
    - ReAct Loop
    - Reflexion (Self-critique)
    - Planning (Task decomposition)
    - Python REPL
    - Sandboxed File I/O
    - Web Search
    """
    
    def __init__(self):
        print("🚀 Initializing Ultimate APEX Agent...")
        
        self.memory = MemorySystem(Config.BASE_DIR)
        self.sandbox = Sandbox(Config.WORKSPACE_DIR)
        self.tools = ToolRegistry(self.sandbox)
        self.brain = ReasoningEngine(self.memory.core.persona)
        self.ssot = SSOT(Config.DB_PATH)  # SQLite logging
        self.execution_history: List[ExecutionContext] = []
        
        print("✅ Ultimate APEX Agent ready!")

    async def run(self, task: str) -> ExecutionContext:
        """Main execution loop: Planning → ReAct → Reflexion"""
        ctx = ExecutionContext(task=task)
        
        # SSOT: Create task record
        task_id = self.ssot.create_task(task)
        
        self._log(f"\n{'='*60}")
        self._log(f"🚀 Ultimate APEX Agent - Final Edition")
        self._log(f"   Task: {task[:80]}...")
        self._log(f"   ID: {task_id}")
        self._log(f"{'='*60}\n")
        
        try:
            # Step 1: Assess complexity and plan if needed
            complexity = await self.brain.assess_complexity(task)
            self._log(f"📊 Complexity: {complexity}/10")
            
            if complexity >= Config.PLANNING_THRESHOLD:
                plan = await self.brain.create_plan(task)
                ctx.plan = plan.steps
                self._log(f"📋 Plan: {len(ctx.plan)} steps")
                for i, step in enumerate(ctx.plan, 1):
                    self._log(f"   {i}. {step}")
            
            # Step 2: ReAct Loop
            consecutive_failures = 0
            
            while ctx.iteration < Config.MAX_ITERATIONS and not ctx.success:
                ctx.iteration += 1
                self._log(f"\n{'─'*40}")
                self._log(f"⚡ Iteration {ctx.iteration}/{Config.MAX_ITERATIONS}")
                
                # Get context
                memory_context = self.memory.get_context(task)
                
                # Think & Decide
                try:
                    decision = await self.brain.think_and_act(
                        memory_context, 
                        task, 
                        self.tools.get_descriptions()
                    )
                except Exception as e:
                    self._log(f"❌ Thinking error: {e}")
                    ctx.errors.append(str(e))
                    consecutive_failures += 1
                    continue
                
                ctx.thoughts.append(decision.thought)
                ctx.actions.append({"action": decision.action.value, "input": decision.action_input})
                
                # SSOT: Log iteration BEFORE execution
                iter_id = self.ssot.log_iteration(
                    task_id, ctx.iteration,
                    decision.thought,
                    decision.action.value,
                    decision.action_input
                )
                
                self._log(f"💭 Thought: {decision.thought[:150]}...")
                self._log(f"⚡ Action: {decision.action.value}")
                self._log(f"   Input: {decision.action_input[:100]}...")
                
                # Execute action
                if decision.action == ActionType.FINAL_ANSWER:
                    ctx.success = True
                    ctx.final_answer = decision.action_input
                    # SSOT: Update iteration
                    self.ssot.update_iteration(iter_id, "FINAL_ANSWER", True)
                    break
                
                observation = await self._execute_action(decision)
                ctx.observations.append(observation)
                
                # SSOT: Update iteration with result
                self.ssot.update_iteration(
                    iter_id, 
                    observation[:2000], 
                    not observation.startswith("ERROR")
                )
                
                self._log(f"👁️ Result: {observation[:200]}...")
                
                # Update working memory
                self.memory.working.add(f"{decision.action.value}: {observation[:100]}")
                
                # Check for errors
                if observation.startswith("ERROR"):
                    consecutive_failures += 1
                    ctx.errors.append(observation)
                    
                    # Reflexion after N failures
                    if consecutive_failures >= Config.REFLECTION_THRESHOLD:
                        self._log(f"🪞 Reflecting on failures...")
                        try:
                            reflection = await self.brain.reflect(
                                task,
                                [str(a) for a in ctx.actions[-5:]],
                                ctx.errors[-5:]
                            )
                            ctx.reflections.append(reflection.key_insight)
                            self._log(f"💡 Insight: {reflection.key_insight}")
                            
                            # SSOT: Log reflection
                            self.ssot.log_reflection(
                                task_id,
                                reflection.what_went_wrong,
                                reflection.key_insight
                            )
                            
                            # Save reflection
                            self.memory.save_knowledge(f"[REFLECTION] {reflection.key_insight}")
                        except:
                            pass
                        consecutive_failures = 0
                else:
                    consecutive_failures = 0
            
            # Handle incomplete
            if not ctx.success:
                ctx.final_answer = await self._generate_partial_answer(ctx)
            
            # Save execution summary
            self._save_execution(ctx)
            
            # SSOT: Complete task
            self.ssot.complete_task(
                task_id,
                "success" if ctx.success else "incomplete",
                ctx.final_answer
            )
            
        except Exception as e:
            ctx.errors.append(str(e))
            ctx.final_answer = f"Error: {e}"
            self._log(f"❌ Fatal error: {e}")
            
            # SSOT: Mark task as failed
            try:
                self.ssot.complete_task(task_id, "error", str(e))
            except:
                pass
        
        finally:
            self.execution_history.append(ctx)
        
        self._log(f"\n{'='*60}")
        self._log(f"{'✅' if ctx.success else '⚠️'} Task {'completed' if ctx.success else 'incomplete'}")
        self._log(f"   Iterations: {ctx.iteration}")
        self._log(f"{'='*60}\n")
        
        return ctx

    async def _execute_action(self, decision: ThoughtAction) -> str:
        """Execute the decided action"""
        action_type = decision.action
        action_input = decision.action_input
        
        if action_type == ActionType.SEARCH_KNOWLEDGE:
            results = self.memory.get_context(action_input)
            return results if results else "No relevant information found."
        
        elif action_type == ActionType.SAVE_KNOWLEDGE:
            self.memory.save_knowledge(action_input)
            
            # Extract and save triplets
            try:
                triplets = await self.brain.extract_triplets(action_input)
                for t in triplets:
                    self.memory.save_triplet(t)
                    self._log(f"   🕸️ Graph: {t.subject} --[{t.predicate}]--> {t.object}")
                return f"Saved knowledge + {len(triplets)} graph triplets"
            except:
                return "Saved to memory"
        
        elif action_type == ActionType.ADD_GRAPH:
            # Format: subject|predicate|object
            parts = action_input.split("|")
            if len(parts) >= 3:
                triplet = KnowledgeTriplet(
                    subject=parts[0].strip(),
                    predicate=parts[1].strip(),
                    object=parts[2].strip()
                )
                return self.memory.save_triplet(triplet)
            return "ERROR: Format should be 'subject|predicate|object'"
        
        elif action_type == ActionType.USE_TOOL:
            # Parse tool call: tool_name(args) or just code for python_repl
            if "(" in action_input and ")" in action_input:
                # Extract tool name and args
                match = re.match(r'(\w+)\((.*)\)$', action_input, re.DOTALL)
                if match:
                    tool_name = match.group(1)
                    tool_args = match.group(2).strip()
                    # Remove quotes if present
                    if (tool_args.startswith('"') and tool_args.endswith('"')) or \
                       (tool_args.startswith("'") and tool_args.endswith("'")):
                        tool_args = tool_args[1:-1]
                    return await self.tools.execute(tool_name, tool_args)
            
            # Default to python_repl if no tool name specified
            return await self.tools.execute("python_repl", action_input)
        
        return "ERROR: Unknown action"

    async def _generate_partial_answer(self, ctx: ExecutionContext) -> str:
        """Generate answer for incomplete task"""
        prompt = f"""Task was not fully completed. Generate a partial answer.

Task: {ctx.task}
Completed actions: {len(ctx.actions)}
Information gathered: {ctx.observations[-5:]}
Errors: {ctx.errors}

Explain what was accomplished and what remains."""

        try:
            return await self.brain.complete(prompt)
        except:
            return "Task incomplete. See logs for details."

    def _save_execution(self, ctx: ExecutionContext):
        """Save execution summary to memory"""
        summary = f"[TASK] {ctx.task[:50]}... | {'Success' if ctx.success else 'Incomplete'} | {ctx.iteration} iterations"
        self.memory.save_knowledge(summary)

    async def chat(self, message: str) -> str:
        """Simple chat mode (no full agent loop)"""
        context = self.memory.get_context(message)
        
        prompt = f"""{context}

User: {message}

Respond helpfully and concisely."""

        try:
            response = await self.brain.complete(prompt)
            self.memory.working.add(f"User: {message}")
            self.memory.working.add(f"APEX: {response[:100]}...")
            return response
        except Exception as e:
            return f"Error: {e}"

    def _log(self, message: str):
        if Config.VERBOSE:
            print(message)


# ==========================================
# 6. CLI Entry Point
# ==========================================

def cmd_run(args):
    """Run a task"""
    task = " ".join(args.task)
    agent = UltimateAPEXAgent()
    result = asyncio.run(agent.run(task))
    
    print("\n" + "="*60)
    print("📝 FINAL ANSWER")
    print("="*60)
    print(result.final_answer)
    
    if args.output:
        with open(args.output, "w") as f:
            json.dump({
                "task": result.task,
                "success": result.success,
                "iterations": result.iteration,
                "answer": result.final_answer,
                "actions": result.actions,
                "errors": result.errors
            }, f, indent=2)
        print(f"\n📁 Saved to {args.output}")


def cmd_chat(args):
    """Interactive chat mode"""
    agent = UltimateAPEXAgent()
    Config.VERBOSE = False
    
    print("\n💬 Ultimate APEX Chat Mode")
    print("   Type 'task: <your task>' for full agent mode")
    print("   Type 'quit' to exit\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break
        
        if not user_input:
            continue
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Bye!")
            break
        
        if user_input.lower().startswith("task:"):
            # Full agent mode
            task = user_input[5:].strip()
            print("\n🚀 Running full agent mode...\n")
            Config.VERBOSE = True
            result = asyncio.run(agent.run(task))
            Config.VERBOSE = False
            print(f"\n🤖 APEX: {result.final_answer}\n")
        else:
            # Simple chat
            response = asyncio.run(agent.chat(user_input))
            print(f"\n🤖 APEX: {response}\n")


def cmd_demo(args):
    """Run demo"""
    agent = UltimateAPEXAgent()
    
    demos = [
        "Calculate the 10th Fibonacci number using Python, then save the result to memory.",
        "What is 2^10? Use python_repl to calculate it.",
    ]
    
    print("\n🎮 Running Demo\n")
    
    for i, task in enumerate(demos, 1):
        print(f"\n{'='*60}")
        print(f"Demo {i}: {task}")
        print("="*60)
        
        result = asyncio.run(agent.run(task))
        print(f"\n✅ Answer: {result.final_answer[:300]}")
        
        if i < len(demos):
            input("\nPress Enter for next demo...")


def cmd_history(args):
    """Show task history from SSOT"""
    ssot = SSOT(Config.DB_PATH)
    
    if args.task_id:
        # Show specific task details
        history = ssot.get_task_history(args.task_id)
        if not history["task"]:
            print(f"Task not found: {args.task_id}")
            return
        
        task = history["task"]
        print(f"\n{'='*60}")
        print(f"📋 Task: {task['title'][:80]}")
        print(f"   ID: {task['id']}")
        print(f"   Status: {task['status']}")
        print(f"   Created: {task['created_at']}")
        print(f"{'='*60}")
        
        print(f"\n📊 Iterations ({len(history['iterations'])}):")
        for it in history["iterations"]:
            status = "✅" if it["success"] else "❌"
            print(f"  {status} [{it['iteration_num']}] {it['action_type']}: {it['action_input'][:50]}...")
            if it["observation"]:
                print(f"      → {it['observation'][:80]}...")
        
        if history["reflections"]:
            print(f"\n🪞 Reflections ({len(history['reflections'])}):")
            for ref in history["reflections"]:
                print(f"  💡 {ref['key_insight'][:100]}")
        
        if task["final_answer"]:
            print(f"\n📝 Final Answer:")
            print(f"  {task['final_answer'][:500]}")
    else:
        # Show recent tasks
        tasks = ssot.get_recent_tasks(args.limit)
        
        if not tasks:
            print("No tasks found.")
            return
        
        print(f"\n📋 Recent Tasks (last {len(tasks)}):")
        print("="*80)
        
        for task in tasks:
            status_icon = {"success": "✅", "incomplete": "⚠️", "error": "❌", "running": "🔄"}.get(task["status"], "❓")
            print(f"{status_icon} [{task['id']}] {task['title'][:60]}...")
            print(f"   Status: {task['status']} | Created: {task['created_at'][:19]}")
        
        print("\nUse 'history --task-id <id>' to see task details.")


def main():
    parser = argparse.ArgumentParser(
        description="Ultimate APEX Agent - Final Edition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python apex_final.py run "Calculate 2^100 using Python"
    python apex_final.py run "Search for latest AI news and summarize"
    python apex_final.py chat
    python apex_final.py demo
    python apex_final.py history
    python apex_final.py history --task-id task_abc123
        """
    )
    
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress verbose output")
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Run command
    run_parser = subparsers.add_parser("run", help="Run a task")
    run_parser.add_argument("task", nargs="+", help="Task to execute")
    run_parser.add_argument("--output", "-o", help="Save result to JSON file")
    run_parser.set_defaults(func=cmd_run)
    
    # Chat command
    chat_parser = subparsers.add_parser("chat", help="Interactive chat mode")
    chat_parser.set_defaults(func=cmd_chat)
    
    # Demo command
    demo_parser = subparsers.add_parser("demo", help="Run demo")
    demo_parser.set_defaults(func=cmd_demo)
    
    # History command
    history_parser = subparsers.add_parser("history", help="Show task history (SSOT)")
    history_parser.add_argument("--task-id", "-t", help="Show specific task details")
    history_parser.add_argument("--limit", "-n", type=int, default=10, help="Number of recent tasks to show")
    history_parser.set_defaults(func=cmd_history)
    
    args = parser.parse_args()
    
    if args.quiet:
        Config.VERBOSE = False
    
    if not args.command:
        # Default: run demo task
        print("No command specified. Running demo task...\n")
        agent = UltimateAPEXAgent()
        result = asyncio.run(agent.run("Calculate 2 + 2 using Python and tell me the result."))
        print(f"\n📝 Answer: {result.final_answer}")
        return
    
    args.func(args)


if __name__ == "__main__":
    main()
