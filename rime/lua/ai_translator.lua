-- -*- coding: utf-8 -*-
-- AI 拼音输入法 Lua Translator(M3)
-- 通过 HTTP 调用本地引擎服务(demo/server.py):
--   GET /api/ime/translate?p=<拼音串>  → 候选行 "文本\t注释"
--   GET /api/ime/commit?t=<上屏文本>   → 上屏文本回流,维护跨应用前文滑窗
-- 引擎侧完成:音节切分 → 词格解码 → LLM 上下文重排(前缀KV复用 + CUDA Graph)

local HTTP = "http://127.0.0.1:8765"

local function urlencode(s)
  s = tostring(s)
  local out = {}
  for i = 1, #s do
    local b = s:byte(i)
    if (b >= 48 and b <= 57) or (b >= 65 and b <= 90) or (b >= 97 and b <= 122)
       or b == 45 or b == 46 or b == 95 or b == 126 then
      out[#out + 1] = string.char(b)
    else
      out[#out + 1] = string.format("%%%02X", b)
    end
  end
  return table.concat(out)
end

local function http_get(path)
  local ok, f = pcall(io.popen,
    string.format('curl.exe -s -m 8 "%s%s"', HTTP, path), "r")
  if not ok or not f then return nil end
  local out = f:read("*a")
  f:close()
  if out == nil or out == "" then return nil end
  return out
end

-- 缓存:同一输入码不重复查询(选词/翻页不会重触发 translate,
-- 但 librime 可能对同一 segment 多次调用)
local cache = { input = nil, cands = nil }

local function translate(input, seg, env)
  -- 整句输入(第一个 segment)才走引擎
  if seg.start ~= 0 or seg._end ~= #input then return end
  if not input:match("^[a-z']+$") then return end

  if cache.input == input and cache.cands then
    for _, c in ipairs(cache.cands) do
      yield(Candidate("ai", seg.start, seg._end, c.text, c.comment))
    end
    return
  end

  local cands = {}
  local resp = http_get("/api/ime/translate?p=" .. urlencode(input))
  if resp then
    local ms = resp:match("MS\t(%S+)") or ""
    for line in resp:gmatch("[^\r\n]+") do
      if not line:match("^MS\t") then
        local text, comment = line:match("^(.-)\t(.*)$")
        if text and #text > 0 then
          cands[#cands + 1] = { text = text, comment = comment or "" }
        end
      end
    end
    if ms ~= "" then
      cands.comment_ms = ms
    end
  end

  for i, c in ipairs(cands) do
    local comment = c.comment
    if i == 1 and cands.comment_ms then
      comment = comment .. " ⚡" .. cands.comment_ms .. "ms"
    end
    yield(Candidate("ai", seg.start, seg._end, c.text, comment))
  end
  cache.input = input
  cache.cands = cands
end

-- 上屏回流:每次 commit 把文本上报引擎,作为下一次输入的前文
local function init(env)
  env.commit_conn = env.engine.context.commit_notifier:connect(function(ctx)
    local text = ctx:get_commit_text()
    if text and #text > 0 then
      http_get("/api/ime/commit?t=" .. urlencode(text))
      cache.input = nil  -- 前文已变,清缓存
      cache.cands = nil
    end
  end)
end

local function fini(env)
  if env.commit_conn then env.commit_conn:disconnect() env.commit_conn = nil end
end

return { init = init, fini = fini, func = translate }
