local FATHERS = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 42, 43, 44 }
local MOTHERS = { 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 45 }

local HEAD_BONE = 31086
local CAM_FOV = 25.0
local CAM_DISTANCE = 0.80
local CAM_Z_OFFSET = 0.03
-- Official GTA Online character creator mugshot room (neutral studio lighting & backdrop)
local STUDIO_COORDS = vector3(402.8664, -996.4108, -99.00027)
local STUDIO_HEADING = 180.0

local MODELS = {
    male = 'mp_m_freemode_01',
    female = 'mp_f_freemode_01',
}

local HAIR_DRAWABLE = {
    male = 0,
    female = 0,
}

local isStudioActive = false
local isCollecting = false
local isBridgeActive = false
local activeCam = nil
local currentGender = 'male'
local pendingCapture = nil
local requestCounter = 0

local function log(msg)
    print(('[FaceForge] %s'):format(msg))
end

local function round4(x)
    return math.floor(x * 10000 + 0.5) / 10000
end

local function randomFloat(minVal, maxVal)
    return round4(minVal + math.random() * (maxVal - minVal))
end

local function clamp(x, minVal, maxVal)
    if x < minVal then return minVal end
    if x > maxVal then return maxVal end
    return x
end

local function randomGaussian(mean, stddev)
    -- Box-Muller transform
    local u1 = math.max(math.random(), 1e-7)
    local u2 = math.random()
    local z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return mean + z0 * stddev
end

-- 70% truncated Gaussian N(0, 0.45) for natural face manifold + 30% uniform [-1, 1] for full boundary coverage
local function sampleFaceFeature()
    if math.random() < 0.7 then
        return round4(clamp(randomGaussian(0.0, 0.45), -1.0, 1.0))
    end
    return randomFloat(-1.0, 1.0)
end

local function loadModel(modelName)
    local hash = GetHashKey(modelName)
    if not IsModelInCdimage(hash) or not IsModelValid(hash) then
        return false
    end
    RequestModel(hash)
    local deadline = GetGameTimer() + 10000
    while not HasModelLoaded(hash) do
        Wait(10)
        if GetGameTimer() > deadline then
            return false
        end
    end
    SetPlayerModel(PlayerId(), hash)
    SetModelAsNoLongerNeeded(hash)
    Wait(150)
    return true
end

local function loadAnimDict(dict)
    if not DoesAnimDictExist(dict) then
        return false
    end
    RequestAnimDict(dict)
    local deadline = GetGameTimer() + 5000
    while not HasAnimDictLoaded(dict) do
        Wait(10)
        if GetGameTimer() > deadline then
            return false
        end
    end
    return true
end

local function cleanPedAppearance(ped, gender)
    ClearAllPedProps(ped)
    SetPedDefaultComponentVariation(ped)
    -- Dark solid top (texture 2 on drawable 0 is dark/black on freemode peds)
    SetPedComponentVariation(ped, 8, 15, 0, 0)
    SetPedComponentVariation(ped, 11, 0, 2, 0)
    -- Fixed hair that does not cover forehead/jaw
    SetPedComponentVariation(ped, 2, HAIR_DRAWABLE[gender] or 0, 0, 0)
    SetPedHairColor(ped, 0, 0)
    -- Disable all head overlays except a fixed neutral eyebrow (overlayId = 2, index = 0 Regular)
    for overlayId = 0, 12 do
        if overlayId == 2 then
            SetPedHeadOverlay(ped, 2, 0, 1.0)
            SetPedHeadOverlayColor(ped, 2, 1, 1, 1)
        else
            SetPedHeadOverlay(ped, overlayId, 255, 0.0)
        end
    end
end

local function teleportToMugshotRoom(ped)
    local interiorId = GetInteriorAtCoords(STUDIO_COORDS.x, STUDIO_COORDS.y, STUDIO_COORDS.z)
    if interiorId ~= 0 then
        LoadInterior(interiorId)
        PinInteriorInMemory(interiorId)
        local deadline = GetGameTimer() + 5000
        while not IsInteriorReady(interiorId) do
            Wait(50)
            if GetGameTimer() > deadline then
                log('WARN: Mugshot interior load timed out, continuing anyway.')
                break
            end
        end
    end

    SetEntityCoordsNoOffset(ped, STUDIO_COORDS.x, STUDIO_COORDS.y, STUDIO_COORDS.z, false, false, false)
    SetEntityHeading(ped, STUDIO_HEADING)
    RequestCollisionAtCoord(STUDIO_COORDS.x, STUDIO_COORDS.y, STUDIO_COORDS.z)
    Wait(300)
end

local function lockPedPose(ped)
    SetEntityHeading(ped, STUDIO_HEADING)
    FreezeEntityPosition(ped, true)
    SetEntityInvincible(ped, true)
    SetBlockingOfNonTemporaryEvents(ped, true)
    SetPedCanPlayAmbientAnims(ped, false)
    SetPedCanPlayAmbientBaseAnims(ped, false)
    SetPedCanPlayGestureAnims(ped, false)
    SetFacialIdleAnimOverride(ped, 'mood_normal_1', 0)

    -- Use a neutral upright idle pose to prevent head bowing
    local dict = 'mp_character_creation@customise@male_a'
    if currentGender == 'female' then
        dict = 'mp_character_creation@customise@female_a'
    end
    if loadAnimDict(dict) then
        TaskPlayAnim(ped, dict, 'loop', 8.0, -8.0, -1, 1, 0.0, false, false, false)
    else
        ClearPedTasksImmediately(ped)
        TaskStandStill(ped, -1)
    end
end

local function aimCameraAtHead(ped)
    local boneIdx = GetPedBoneIndex(ped, HEAD_BONE)
    local headPos = GetWorldPositionOfEntityBone(ped, boneIdx)
    local forward = GetEntityForwardVector(ped)

    local camPos = vector3(
        headPos.x + forward.x * CAM_DISTANCE,
        headPos.y + forward.y * CAM_DISTANCE,
        headPos.z + CAM_Z_OFFSET
    )

    if not activeCam or not DoesCamExist(activeCam) then
        activeCam = CreateCam('DEFAULT_SCRIPTED_CAMERA', true)
    end

    SetCamCoord(activeCam, camPos.x, camPos.y, camPos.z)
    PointCamAtCoord(activeCam, headPos.x, headPos.y, headPos.z + CAM_Z_OFFSET)
    SetCamFov(activeCam, CAM_FOV)
    RenderScriptCams(true, false, 0, true, false)

    -- Keep eyes and head looking straight into the camera lens
    TaskLookAtCoord(ped, camPos.x, camPos.y, camPos.z, 5000, 2048, 3)
end

local function applyEnvironment()
    ClearOverrideWeather()
    ClearWeatherTypePersist()
    -- Overcast gives soft, even diffused lighting without harsh midday eye-socket shadows
    SetWeatherTypeNowPersist('OVERCAST')
    SetWeatherTypeNow('OVERCAST')
    NetworkOverrideClockTime(12, 0, 0)
    DisplayHud(false)
    DisplayRadar(false)
end

local function setupStudio(gender)
    gender = (gender == 'female') and 'female' or 'male'
    currentGender = gender

    local modelName = MODELS[gender]
    log(('Setting up studio for %s (%s)...'):format(gender, modelName))

    if not loadModel(modelName) then
        log('ERROR: Failed to load model ' .. modelName)
        return false
    end

    local ped = PlayerPedId()
    teleportToMugshotRoom(ped)
    cleanPedAppearance(ped, gender)
    lockPedPose(ped)

    applyEnvironment()
    isStudioActive = true
    Wait(200)
    aimCameraAtHead(ped)

    log('Studio ready. Use /ff_random, /ff_shot, /ff_collect <gender> <count>, or /ff_stop.')
    return true
end

local function stopStudio()
    isCollecting = false
    if isBridgeActive then
        isBridgeActive = false
        TriggerServerEvent('faceforge:bridgeUnregister')
    end
    isStudioActive = false
    pendingCapture = nil

    if activeCam and DoesCamExist(activeCam) then
        RenderScriptCams(false, false, 0, true, false)
        DestroyCam(activeCam, false)
        activeCam = nil
    end

    local ped = PlayerPedId()
    ClearPedTasksImmediately(ped)
    TaskClearLookAt(ped)
    SetPedCanPlayAmbientAnims(ped, true)
    SetPedCanPlayAmbientBaseAnims(ped, true)
    SetPedCanPlayGestureAnims(ped, true)
    FreezeEntityPosition(ped, false)
    SetEntityInvincible(ped, false)
    SetBlockingOfNonTemporaryEvents(ped, false)
    DisplayHud(true)
    DisplayRadar(true)
    log('Studio stopped and camera/HUD restored.')
end

local function generateRandomParams(gender)
    local father = FATHERS[math.random(1, #FATHERS)]
    local mother = MOTHERS[math.random(1, #MOTHERS)]
    local shapeMix = randomFloat(0.0, 1.0)
    local skinMix = randomFloat(0.0, 1.0)
    local features = {}
    for i = 1, 20 do
        features[i] = sampleFaceFeature()
    end

    return {
        schema_version = 1,
        gender = gender,
        model = MODELS[gender],
        father = father,
        mother = mother,
        shape_mix = shapeMix,
        skin_mix = skinMix,
        face_features = features,
        camera = {
            fov = CAM_FOV,
            distance = CAM_DISTANCE,
            bone = HEAD_BONE,
        },
    }
end

local function applyFaceParams(ped, params)
    -- Standard GTA V / FiveM convention: shapeFirstID = mother (0.0), shapeSecondID = father (1.0)
    SetPedHeadBlendData(
        ped,
        params.mother, params.father, 0,
        params.mother, params.father, 0,
        params.shape_mix, params.skin_mix, 0.0,
        false
    )

    local deadline = GetGameTimer() + 3000
    while not HasPedHeadBlendFinished(ped) do
        Wait(0)
        if GetGameTimer() > deadline then
            log('WARN: HasPedHeadBlendFinished timed out (3000ms)')
            return false
        end
    end

    for i = 0, 19 do
        SetPedFaceFeature(ped, i, params.face_features[i + 1])
    end

    -- Re-apply fixed neutral eyebrows (index 0 = Regular) AFTER head blend finishes
    SetPedHeadOverlay(ped, 2, 0, 1.0)
    SetPedHeadOverlayColor(ped, 2, 1, 1, 1)

    -- Wait a few frames for GPU render pipeline to commit updated mesh
    for _ = 1, 4 do
        Wait(0)
    end
    Wait(80)
    return true
end

-- Keep HUD hidden and midday overcast lighting locked while studio is active
CreateThread(function()
    while true do
        if isStudioActive then
            HideHudAndRadarThisFrame()
            NetworkOverrideClockTime(12, 0, 0)
            SetWeatherTypeNowPersist('OVERCAST')
            Wait(0)
        else
            Wait(250)
        end
    end
end)

RegisterNetEvent('faceforge:smokeShotDone', function(res)
    if res and res.ok then
        log(('Smoke screenshot OK! Saved %d bytes to %s'):format(res.bytes or 0, res.path or 'unknown'))
    else
        log(('Smoke screenshot FAILED: %s'):format(res and res.error or 'unknown error'))
    end
end)

RegisterNetEvent('faceforge:captureDone', function(res)
    if pendingCapture and res and res.reqId == pendingCapture.reqId then
        pendingCapture.done = true
        pendingCapture.result = res
    end
end)

RegisterCommand('ff_shot', function()
    log('Requesting smoke test screenshot...')
    TriggerServerEvent('faceforge:smokeShot')
end, false)

RegisterCommand('ff_setup', function(_, args)
    local gender = args[1] or 'male'
    CreateThread(function()
        setupStudio(gender)
    end)
end, false)

RegisterCommand('ff_random', function()
    CreateThread(function()
        if not isStudioActive then
            if not setupStudio(currentGender) then return end
        end
        local ped = PlayerPedId()
        local params = generateRandomParams(currentGender)
        applyFaceParams(ped, params)
        aimCameraAtHead(ped)
        log(('Applied random %s face: father=%d mother=%d shape=%.2f skin=%.2f'):format(
            params.gender, params.father, params.mother, params.shape_mix, params.skin_mix
        ))
    end)
end, false)

local function captureAndSave(paramsToSave)
    requestCounter = requestCounter + 1
    local reqId = requestCounter
    pendingCapture = { reqId = reqId, done = false, result = nil }
    if paramsToSave then
        TriggerServerEvent('faceforge:captureSample', reqId, paramsToSave)
    else
        TriggerServerEvent('faceforge:warmupShot', reqId)
    end

    local deadline = GetGameTimer() + 30000
    while pendingCapture and not pendingCapture.done and isCollecting do
        Wait(10)
        if GetGameTimer() > deadline then
            break
        end
    end

    local res = pendingCapture and pendingCapture.result or nil
    pendingCapture = nil
    return res
end

RegisterCommand('ff_collect', function(_, args)
    if isCollecting then
        log('Collection is already running. Use /ff_stop to cancel.')
        return
    end

    local gender = (args[1] == 'female') and 'female' or 'male'
    local count = tonumber(args[2]) or 10
    if count < 1 then count = 1 end

    CreateThread(function()
        if not setupStudio(gender) then
            return
        end

        isCollecting = true
        local ped = PlayerPedId()
        local okCount = 0
        local failCount = 0

        log(('Starting batch collection: gender=%s, count=%d (press F8 to close console in 3s...)'):format(gender, count))
        Wait(3000)

        local startTime = GetGameTimer()
        local prevParams = nil

        -- Pipelined capture: GTAV Enhanced cfx-game-view lags by exactly 1 capture call,
        -- so capturing after applying face i returns face (i - 1).
        for i = 1, count do
            if not isCollecting then
                log('Collection cancelled by user.')
                break
            end

            local params = generateRandomParams(gender)
            local applied = applyFaceParams(ped, params)
            if not applied then
                failCount = failCount + 1
                log(('Sample %d/%d skipped (head blend timeout).'):format(i, count))
            else
                aimCameraAtHead(ped)
                Wait(120)

                local res = captureAndSave(prevParams)
                if prevParams ~= nil then
                    if res and res.ok then
                        okCount = okCount + 1
                        log(('[%d/%d] Saved %s (%d bytes)'):format(okCount, count, res.id, res.bytes or 0))
                    else
                        failCount = failCount + 1
                        log(('[%d/%d] FAILED: %s'):format(okCount + failCount, count, res and res.error or 'timeout'))
                    end
                end
                prevParams = params
            end
        end

        -- Flush the final latched face
        if prevParams ~= nil and isCollecting then
            local res = captureAndSave(prevParams)
            if res and res.ok then
                okCount = okCount + 1
                log(('[%d/%d] Saved %s (%d bytes)'):format(okCount, count, res.id, res.bytes or 0))
            else
                failCount = failCount + 1
                log(('[%d/%d] FAILED: %s'):format(okCount + failCount, count, res and res.error or 'timeout'))
            end
        end

        local elapsedSec = (GetGameTimer() - startTime) / 1000.0
        log(('Batch finished: ok=%d, failed=%d, elapsed=%.1fs (%.2fs/img)'):format(
            okCount, failCount, elapsedSec, okCount > 0 and (elapsedSec / okCount) or 0.0
        ))
        isCollecting = false
    end)
end, false)

RegisterCommand('ff_verify_sync', function()
    if isCollecting then
        log('Collection is already running. Use /ff_stop to cancel.')
        return
    end
    CreateThread(function()
        if not setupStudio('male') then return end
        isCollecting = true
        local ped = PlayerPedId()

        log('Sync verification: 3 extreme alternating faces (close F8 in 3s...)')
        Wait(3000)

        local presets = {
            -- Preset A: extreme -1.0 features (small upturned nose, thick lips, wide open eyes)
            { father = 0, mother = 21, shape_mix = 0.0, skin_mix = 0.0, fill = -1.0 },
            -- Preset B: extreme +1.0 features (big long nose, thin lips, squinted eyes)
            { father = 14, mother = 33, shape_mix = 1.0, skin_mix = 1.0, fill = 1.0 },
            -- Preset C: back to Preset A (must match image 1!)
            { father = 0, mother = 21, shape_mix = 0.0, skin_mix = 0.0, fill = -1.0 },
        }

        local startTime = GetGameTimer()
        local prevParams = nil
        local savedIdx = 0

        for _, p in ipairs(presets) do
            if not isCollecting then break end
            local feats = {}
            for k = 1, 20 do feats[k] = p.fill end
            local params = {
                schema_version = 1,
                gender = 'male',
                model = MODELS.male,
                father = p.father,
                mother = p.mother,
                shape_mix = p.shape_mix,
                skin_mix = p.skin_mix,
                face_features = feats,
                camera = { fov = CAM_FOV, distance = CAM_DISTANCE, bone = HEAD_BONE },
            }
            applyFaceParams(ped, params)
            aimCameraAtHead(ped)
            Wait(120)

            local res = captureAndSave(prevParams)
            if prevParams ~= nil then
                savedIdx = savedIdx + 1
                log(('Sync [%d/3]: ok=%s id=%s bytes=%s'):format(
                    savedIdx, tostring(res and res.ok), tostring(res and res.id), tostring(res and res.bytes)
                ))
            end
            prevParams = params
        end

        if prevParams ~= nil and isCollecting then
            local res = captureAndSave(prevParams)
            savedIdx = savedIdx + 1
            log(('Sync [%d/3]: ok=%s id=%s bytes=%s'):format(
                savedIdx, tostring(res and res.ok), tostring(res and res.id), tostring(res and res.bytes)
            ))
        end

        local elapsedSec = (GetGameTimer() - startTime) / 1000.0
        log(('Sync verification done in %.1fs (%.2fs/img)'):format(elapsedSec, elapsedSec / 3.0))
        isCollecting = false
    end)
end, false)

RegisterCommand('ff_collect_parents', function(_, args)
    if isCollecting then
        log('Collection is already running. Use /ff_stop to cancel.')
        return
    end

    local gender = (args[1] == 'female') and 'female' or 'male'
    local subdir = 'parents_' .. gender

    CreateThread(function()
        if not setupStudio(gender) then
            return
        end

        isCollecting = true
        local ped = PlayerPedId()
        local zeroFeatures = {}
        for k = 1, 20 do zeroFeatures[k] = 0.0 end

        local queue = {}
        -- 22 pure mothers: shape_mix = 0.0, skin_mix = 0.0, all face_features = 0.0
        for _, mId in ipairs(MOTHERS) do
            table.insert(queue, {
                schema_version = 1,
                subdir = subdir,
                custom_id = ('mother_%02d'):format(mId),
                parent_role = 'mother',
                gender = gender,
                model = MODELS[gender],
                father = FATHERS[1],
                mother = mId,
                shape_mix = 0.0,
                skin_mix = 0.0,
                face_features = zeroFeatures,
                camera = { fov = CAM_FOV, distance = CAM_DISTANCE, bone = HEAD_BONE },
            })
        end
        -- 24 pure fathers: shape_mix = 1.0, skin_mix = 1.0, all face_features = 0.0
        for _, fId in ipairs(FATHERS) do
            table.insert(queue, {
                schema_version = 1,
                subdir = subdir,
                custom_id = ('father_%02d'):format(fId),
                parent_role = 'father',
                gender = gender,
                model = MODELS[gender],
                father = fId,
                mother = MOTHERS[1],
                shape_mix = 1.0,
                skin_mix = 1.0,
                face_features = zeroFeatures,
                camera = { fov = CAM_FOV, distance = CAM_DISTANCE, bone = HEAD_BONE },
            })
        end

        local total = #queue
        local okCount = 0
        local failCount = 0
        log(('Starting pure-parent reference capture: gender=%s, total=%d -> output/%s/ (close F8 in 3s...)'):format(
            gender, total, subdir
        ))
        Wait(3000)

        local startTime = GetGameTimer()
        local prevParams = nil

        for i, params in ipairs(queue) do
            if not isCollecting then
                log('Parent capture cancelled by user.')
                break
            end

            local applied = applyFaceParams(ped, params)
            if not applied then
                failCount = failCount + 1
                log(('Parent %d/%d (%s) skipped (head blend timeout).'):format(i, total, params.custom_id))
            else
                aimCameraAtHead(ped)
                Wait(120)

                local res = captureAndSave(prevParams)
                if prevParams ~= nil then
                    if res and res.ok then
                        okCount = okCount + 1
                        log(('[%d/%d] Saved %s/%s (%d bytes)'):format(okCount, total, subdir, res.id, res.bytes or 0))
                    else
                        failCount = failCount + 1
                        log(('[%d/%d] FAILED: %s'):format(okCount + failCount, total, res and res.error or 'timeout'))
                    end
                end
                prevParams = params
            end
        end

        if prevParams ~= nil and isCollecting then
            local res = captureAndSave(prevParams)
            if res and res.ok then
                okCount = okCount + 1
                log(('[%d/%d] Saved %s/%s (%d bytes)'):format(okCount, total, subdir, res.id, res.bytes or 0))
            else
                failCount = failCount + 1
                log(('[%d/%d] FAILED: %s'):format(okCount + failCount, total, res and res.error or 'timeout'))
            end
        end

        local elapsedSec = (GetGameTimer() - startTime) / 1000.0
        log(('Pure-parent capture finished: ok=%d, failed=%d, elapsed=%.1fs (%.2fs/img)'):format(
            okCount, failCount, elapsedSec, okCount > 0 and (elapsedSec / okCount) or 0.0
        ))
        isCollecting = false
    end)
end, false)

local function applyAppearanceParams(ped, gender, app)
    -- Reset overlays/hair to clean studio defaults first so switching presets never leaks old beard/hair
    SetPedComponentVariation(ped, 2, HAIR_DRAWABLE[gender] or 0, 0, 0)
    SetPedHairColor(ped, 0, 0)
    SetPedEyeColor(ped, 5)
    for overlayId = 0, 12 do
        if overlayId == 2 then
            SetPedHeadOverlay(ped, 2, 0, 1.0)
            SetPedHeadOverlayColor(ped, 2, 1, 1, 1)
        else
            SetPedHeadOverlay(ped, overlayId, 255, 0.0)
        end
    end

    if not app then
        return
    end

    if app.eye_color ~= nil then
        SetPedEyeColor(ped, tonumber(app.eye_color) or 5)
    end

    if app.eyebrows then
        local style = tonumber(app.eyebrows.style) or 0
        local opacity = (tonumber(app.eyebrows.opacity) or 1.0) + 0.0
        local color = tonumber(app.eyebrows.color) or 1
        SetPedHeadOverlay(ped, 2, style, opacity)
        SetPedHeadOverlayColor(ped, 2, 1, color, color)
    end

    if app.facial_hair then
        local style = tonumber(app.facial_hair.style) or 255
        local opacity = (tonumber(app.facial_hair.opacity) or 0.0) + 0.0
        local color = tonumber(app.facial_hair.color) or 1
        SetPedHeadOverlay(ped, 1, style, opacity)
        if style ~= 255 then
            SetPedHeadOverlayColor(ped, 1, 1, color, color)
        end
    end

    if app.ageing then
        local style = tonumber(app.ageing.style) or 255
        local opacity = (tonumber(app.ageing.opacity) or 0.0) + 0.0
        SetPedHeadOverlay(ped, 3, style, opacity)
    end

    if app.complexion then
        local style = tonumber(app.complexion.style) or 255
        local opacity = (tonumber(app.complexion.opacity) or 0.0) + 0.0
        SetPedHeadOverlay(ped, 6, style, opacity)
    end

    if app.sun_damage then
        local style = tonumber(app.sun_damage.style) or 255
        local opacity = (tonumber(app.sun_damage.opacity) or 0.0) + 0.0
        SetPedHeadOverlay(ped, 7, style, opacity)
    end

    if app.moles_freckles then
        local style = tonumber(app.moles_freckles.style) or 255
        local opacity = (tonumber(app.moles_freckles.opacity) or 0.0) + 0.0
        SetPedHeadOverlay(ped, 9, style, opacity)
    end

    if app.hair then
        local drawable = tonumber(app.hair.drawable) or (HAIR_DRAWABLE[gender] or 0)
        local color = tonumber(app.hair.color) or 0
        local highlight = tonumber(app.hair.highlight) or color
        SetPedComponentVariation(ped, 2, drawable, 0, 0)
        SetPedHairColor(ped, color, highlight)
    end
end

RegisterNetEvent('faceforge:applyParams', function(res)
    if not res or not res.ok or not res.params then
        log(('ff_apply FAILED: %s'):format(res and res.error or 'invalid payload'))
        return
    end
    local params = res.params
    local gender = (params.gender == 'female') and 'female' or 'male'

    CreateThread(function()
        if not isStudioActive or currentGender ~= gender then
            if not setupStudio(gender) then return end
        end
        local ped = PlayerPedId()
        if not applyFaceParams(ped, params) then
            log('ff_apply WARN: head blend timed out')
            return
        end
        applyAppearanceParams(ped, gender, params.appearance)
        aimCameraAtHead(ped)
        log(('Applied %s: gender=%s mother=%d father=%d shape=%.2f skin=%.2f appearance=%s'):format(
            res.file or 'apply.json', gender, params.mother, params.father, params.shape_mix, params.skin_mix,
            params.appearance and 'yes' or 'no'
        ))
    end)
end)

RegisterCommand('ff_apply', function(_, args)
    local fileName = args[1] or 'apply.json'
    log(('Loading face params from output/%s...'):format(fileName))
    TriggerServerEvent('faceforge:requestApply', fileName)
end, false)

local function captureBridgeItem(batchId, itemId)
    requestCounter = requestCounter + 1
    local reqId = requestCounter
    pendingCapture = { reqId = reqId, done = false, result = nil }
    if itemId ~= nil then
        TriggerServerEvent('faceforge:bridgeCaptureSample', reqId, batchId, itemId)
    else
        TriggerServerEvent('faceforge:warmupShot', reqId)
    end

    local deadline = GetGameTimer() + 30000
    while pendingCapture and not pendingCapture.done and isBridgeActive do
        Wait(10)
        if GetGameTimer() > deadline then
            break
        end
    end

    local res = pendingCapture and pendingCapture.result or nil
    pendingCapture = nil
    return res
end

RegisterCommand('ff_bridge', function(_, args)
    if isCollecting then
        log('Cannot start bridge while collection is running. Use /ff_stop first.')
        return
    end
    local gender = (args[1] == 'female') and 'female' or 'male'
    CreateThread(function()
        if not setupStudio(gender) then
            return
        end
        local ped = PlayerPedId()
        local meta = {
            gender = gender,
            num_hair = GetNumberOfPedDrawableVariations(ped, 2),
            num_beards = GetNumHeadOverlayValues(1),
            num_eyebrows = GetNumHeadOverlayValues(2),
        }
        isBridgeActive = true
        TriggerServerEvent('faceforge:bridgeRegister', meta)
        log(('Bridge ACTIVE (gender=%s, hair=%d, beards=%d, brows=%d). Close F8 and run Python scripts; use /ff_stop to exit.'):format(
            gender, meta.num_hair, meta.num_beards, meta.num_eyebrows
        ))
    end)
end, false)

RegisterNetEvent('faceforge:bridgeRunBatch', function(req)
    if not isBridgeActive or not req or not req.batch_id or not req.items then
        return
    end

    CreateThread(function()
        local gender = (req.gender == 'female') and 'female' or 'male'
        if not isStudioActive or currentGender ~= gender then
            if not setupStudio(gender) then
                TriggerServerEvent('faceforge:bridgeBatchDone', {
                    batch_id = req.batch_id,
                    ok = 0,
                    failed = #req.items,
                    total = #req.items,
                    elapsed_sec = 0.0,
                    error = 'setupStudio failed',
                })
                return
            end
        end

        local ped = PlayerPedId()
        local items = req.items
        local total = #items
        local okCount = 0
        local failCount = 0
        local startTime = GetGameTimer()
        local prevItem = nil

        -- Pipelined capture (same 1-frame lag alignment verified by ff_verify_sync)
        for i = 1, total do
            if not isBridgeActive then
                break
            end
            local item = items[i]
            local applied = applyFaceParams(ped, item)
            if not applied then
                failCount = failCount + 1
            else
                applyAppearanceParams(ped, gender, item.appearance)
                aimCameraAtHead(ped)
                Wait(120)

                local res = captureBridgeItem(req.batch_id, prevItem and prevItem.id or nil)
                if prevItem ~= nil then
                    if res and res.ok then
                        okCount = okCount + 1
                    else
                        failCount = failCount + 1
                    end
                end
                prevItem = item
            end
        end

        -- Flush the final latched face
        if prevItem ~= nil and isBridgeActive then
            local res = captureBridgeItem(req.batch_id, prevItem.id)
            if res and res.ok then
                okCount = okCount + 1
            else
                failCount = failCount + 1
            end
        end

        local elapsedSec = (GetGameTimer() - startTime) / 1000.0
        log(('Bridge batch %s finished: ok=%d/%d in %.1fs'):format(req.batch_id, okCount, total, elapsedSec))
        TriggerServerEvent('faceforge:bridgeBatchDone', {
            batch_id = req.batch_id,
            ok = okCount,
            failed = failCount,
            total = total,
            elapsed_sec = elapsedSec,
        })
    end)
end)

RegisterCommand('ff_stop', function()
    stopStudio()
end, false)
