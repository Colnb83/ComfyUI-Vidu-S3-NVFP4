'use strict'
const { app } = require('electron')
const path = require('node:path')
const base = require('./package.json')
const { bootTarget, rollback } = require('./updates')

const target = app.isPackaged ? bootTarget(process.resourcesPath, base) : null
if (target) {
  try {
    require(path.join(target, 'main.js'))
  } catch (error) {
    rollback(process.resourcesPath, path.basename(target), true)
    console.error('Unable to load the installed update:', error.message)
    require('./main.js')
  }
} else {
  require('./main.js')
}
