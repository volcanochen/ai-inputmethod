-- -*- coding: utf-8 -*-
-- AI 拼音输入法 Lua Translator(M3,文件桥版)
-- 与引擎服务(demo/server.py)通过本地文件桥通信,不再使用 io.popen/curl——
-- 进程 spawn 在输入服务进程(WeaselServer)内有挂死风险(M3 实测导致系统级卡死)。
--   request.txt : Lua 写当前拼音串
--   response.txt: 引擎看门狗原子替换 "p=<拼音>\nMS=<耗时>\nC=候选\t注释"
--   commit.txt  : Lua 追加上屏文本,引擎读增量回流前文滑窗
-- Lua 侧只做本地小文件读写(微秒级,有界轮询≤100ms),引擎宕机时最坏是无候选,不会挂死。

local BRIDGE = (os and os.getenv and os.getenv("APPDATA") or "") .. "\\Rime\\ai_bridge"

local function read_file(path)
  local f = io.open(path, "r")
  if not f then return nil end
  local d = f:read("*a")
  f:close()
  return d
end

local function write_file(path, content, mode)
  local f = io.open(path, mode or "w")
  if not f then return false end
  f:write(content)
  f:close()
  return true
end

-- 缓存:同一输入码不重复发起请求
local cache = { input = nil, cands = nil, ms = nil }

local function translate(input, seg, env)
  -- input 是本段的原始码;逐字上屏后剩余拼音会作为新段再次进来(段起点不再
  -- 是 0),只要求段跨度与其码长一致,且是纯拼音
  if (seg._end - seg.start) ~= #input then return end
  if not input:match("^[a-z']+$") then return end

  -- 不缓存候选(用户反馈:AI 完成后显示不更新)——每次都新鲜轮询,
  -- 引擎同步路径典型 ~30ms,重复输入也能拿到最新 AI 结果

  -- 发起请求,并在有界窗口内轮询响应(本地文件读无阻塞风险)
  -- 协议:引擎同步优先(典型 ~30ms 一次写 final);慢路径才两阶段(base 先出)
  -- final 常态远快于窗口,只在冷桶等极端场景等满窗口后显示基线候选
  write_file(BRIDGE .. "\\request.txt", input .. "\n")
  local cands, ms, xctx, stage_out, ysyl, moves = {}, nil, nil, nil, nil, nil
  local deadline = os.clock() + 0.30
  while os.clock() < deadline do
    local resp = read_file(BRIDGE .. "\\response.txt")
    if resp and #resp > 0 then
      local p = resp:match("^p=([^\r\n]+)")
      if p == input then
        local stage = resp:match("\nS=([^\r\n]+)")
        local cur = {}
        for line in resp:gmatch("[^\r\n]+") do
          local text, comment = line:match("^C=(.-)\t(.*)$")
          if text and #text > 0 then
            cur[#cur + 1] = { text = text, comment = comment or "" }
          end
        end
        ms = resp:match("\nMS=([^\r\n]+)")
        xctx = resp:match("\nX=([^\r\n]+)")
        ysyl = resp:match("\nY=([^\r\n]+)")
        moves = resp:match("\nM=([^\r\n]+)")
        stage_out = stage
        cands = cur
        if stage == nil or stage == "final" then break end
      end
    end
  end

  for i, c in ipairs(cands) do
    local is_sgl = c.comment == "单"
    local comment = is_sgl and "单字" or c.comment
    if i == 1 then
      -- 首选注释:耗时 + 本次重排实际使用的前文(让用户知道上下文来源)
      comment = comment .. " ⚡" .. (ms or "?") .. "ms"
      if xctx and #xctx > 0 then
        comment = comment .. " · 前文:" .. xctx
        if stage_out == "base" then
          comment = comment .. "(AI计算中)"
        end
      end
      -- AI 相对词频序的调整提示(只取前两个,注释太长挤占候选窗)
      if moves and #moves > 0 then
        local m1, m2 = moves:match("^([^、]+)、([^、]+)")
        comment = comment .. " · AI调整:" .. (m2 and (m1 .. "、" .. m2) or m1)
      end
    end
    -- 单字候选只覆盖首音节(Y= 首音节):选中后剩余拼音保留,继续选下一字
    -- 构成词(如 jieping → 选"截"→ ping → 选"屏" = 截屏)
    if is_sgl and ysyl and #ysyl > 0 and (seg.start + #ysyl) < seg._end then
      yield(Candidate("syl", seg.start, seg.start + #ysyl, c.text, comment))
    else
      yield(Candidate("ai", seg.start, seg._end, c.text, comment))
    end
  end
end

-- 上屏回流:每次 commit 把文本追加到桥文件,引擎看门狗读增量并入前文滑窗
local function init(env)
  -- 桥目录:优先 APPDATA 环境变量,回退到 schema 里的 ai_bridge_dir
  local dir = (os and os.getenv and os.getenv("APPDATA") or "")
  if dir ~= "" then
    dir = dir .. "\\Rime\\ai_bridge"
  else
    dir = env.engine.schema.config:get_string("ai_bridge_dir") or ""
  end
  BRIDGE = dir
  env.commit_conn = env.engine.context.commit_notifier:connect(function(ctx)
    local text = ctx:get_commit_text()
    if text and #text > 0 then
      write_file(BRIDGE .. "\\commit.txt", text .. "\n", "a")
      cache.input = nil
      cache.cands = nil
    end
  end)
end

local function fini(env)
  if env.commit_conn then env.commit_conn:disconnect() env.commit_conn = nil end
end

return { init = init, fini = fini, func = translate }
