const { app, BrowserWindow, dialog } = require('electron');
const path = require('path');
const fs = require('fs');
const { execFileSync, spawn } = require('child_process');

let mainWindow;
let pythonProcess;
let appUrl = 'http://localhost:3000';
let isQuitting = false;

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1400,
    height: 900,
    minWidth: 1024,
    minHeight: 700,
    autoHideMenuBar: true,
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
    },
  });
  mainWindow.webContents.setZoomFactor(1.1);
  mainWindow.maximize();

  mainWindow.loadURL(appUrl).catch((err) => {
    console.error('Failed to load:', err);
    dialog.showErrorBox(
      'Không thể mở giao diện',
      `Không tải được giao diện từ:\n${appUrl}\n\n${err.message}`
    );
  });

  // Open DevTools in development
  // mainWindow.webContents.openDevTools();
}

function findPythonCommand() {
  if (app.isPackaged && process.platform === 'win32') {
    const bundledPython = path.join(
      process.resourcesPath,
      'python-runtime',
      'python.exe'
    );
    return fs.existsSync(bundledPython)
      ? { command: bundledPython, args: [] }
      : null;
  }

  const candidates = [];

  if (process.platform === 'win32') {
    try {
      const installedPaths = execFileSync('py', ['-0p'], {
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'ignore'],
        windowsHide: true,
      });
      for (const line of installedPaths.split(/\r?\n/)) {
        const match = line.match(/([A-Z]:\\.+?python(?:w)?\.exe)\s*$/i);
        if (match && fs.existsSync(match[1])) {
          candidates.push({ command: match[1], args: [] });
        }
      }
    } catch {
      // The Python launcher is optional; PATH and bundled interpreters are checked below.
    }
  }

  candidates.push(
    { command: 'python', args: [] },
    { command: 'python3', args: [] },
    ...(process.platform === 'win32' ? [{ command: 'py', args: ['-3'] }] : []),
    { command: path.join(__dirname, 'build', 'python-runtime', 'python.exe'), args: [] }
  );

  const checked = new Set();
  for (const candidate of candidates) {
    const key = `${candidate.command}\0${candidate.args.join('\0')}`;
    if (checked.has(key)) continue;
    checked.add(key);

    try {
      execFileSync(candidate.command, [...candidate.args, '--version'], {
        stdio: 'ignore',
        windowsHide: true,
      });
      return candidate;
    } catch {
      // Try the next registered interpreter or launcher.
    }
  }

  return null;
}

app.whenReady().then(async () => {
  if (app.isPackaged) {
    process.env.NODE_ENV = 'production';
    process.env.HOST = '127.0.0.1';
    process.env.PORT = '0';
  }

  const serverModule = app.isPackaged
    ? require(path.join(__dirname, 'dist', 'server.cjs'))
    : null;

  const pythonCommand = findPythonCommand();
  const pythonScript = app.isPackaged
    ? path.join(process.resourcesPath, 'app.asar.unpacked', 'python_ai', 'inference_server.py')
    : path.join(__dirname, 'python_ai', 'inference_server.py');
  const bundledRuntimeRequired = app.isPackaged && process.platform === 'win32';

  if (!pythonCommand) {
    dialog.showErrorBox(
      bundledRuntimeRequired ? 'Thiếu Python đi kèm ứng dụng' : 'Không tìm thấy Python',
      bundledRuntimeRequired
        ? 'Bộ cài thiếu runtime Python AI. Hãy build lại ứng dụng bằng lệnh "npm run electron:build" và cài lại từ bộ cài mới.'
        : 'Không tìm thấy Python để chạy AI service. Hãy cài Python 3.11 trở lên hoặc tạo môi trường Python trước khi chạy ứng dụng ở chế độ phát triển.'
    );
  } else if (!fs.existsSync(pythonScript)) {
    dialog.showErrorBox(
      'Thiếu tệp Python',
      `Không tìm thấy mã khởi động Python:\n${pythonScript}\n\nHãy cài lại ứng dụng từ bộ cài mới nhất.`
    );
  } else {
    console.log('Using Python:', pythonCommand.command, ...pythonCommand.args);
    pythonProcess = spawn(
      pythonCommand.command,
      [...pythonCommand.args, pythonScript],
      {
        cwd: path.dirname(pythonScript),
      env: {
        ...process.env,
        PORT: process.env.PYTHON_AI_PORT || '8000',
        PYTHONNOUSERSITE: '1',
        PYTHONUTF8: '1',
      },
      stdio: 'inherit',
      windowsHide: true,
    }
    );

    pythonProcess.on('error', (err) => {
      console.error('Failed to start Python:', err);
      dialog.showErrorBox(
        'Không thể chạy Python',
        `Đã tìm thấy Python tại:\n${pythonCommand.command}\n\nNhưng Windows không thể khởi chạy nó.\n\n${err.message}`
      );
    });

    pythonProcess.on('exit', (code, signal) => {
      if (code !== 0 && !isQuitting) {
        console.error(`Python AI service exited: code=${code}, signal=${signal}`);
        dialog.showErrorBox(
          'Không thể khởi động AI',
          `Python AI service đã dừng (mã: ${code ?? 'không rõ'}${signal ? `, tín hiệu: ${signal}` : ''}).\n\nXem log ứng dụng để biết chi tiết.`
        );
      }
    });
  }

  if (serverModule) {
    const server = await serverModule.serverReady;
    const address = server.address();
    if (!address || typeof address === 'string') {
      throw new Error('Không lấy được địa chỉ của máy chủ API local.');
    }
    appUrl = `http://127.0.0.1:${address.port}`;
  }

  createWindow();
}).catch((err) => {
  console.error('Failed to start application:', err);
  if (pythonProcess) pythonProcess.kill();
  dialog.showErrorBox(
    'Không thể khởi động ứng dụng',
    `Không khởi động được máy chủ local.\n\n${err.message}`
  );
  app.quit();
});

app.on('window-all-closed', () => {
  isQuitting = true;
  if (pythonProcess) pythonProcess.kill();
  app.quit();
});

app.on('activate', () => {
  if (BrowserWindow.getAllWindows().length === 0) {
    createWindow();
  }
});
